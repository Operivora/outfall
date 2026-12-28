"""Tests for the llama.cpp launch environment and OS-aware binary discovery.

Covers ADR-014: the child process gets the binary directory and runtime
library directories on the OS loader path (`PATH` on Windows, `LD_LIBRARY_PATH`
on Linux, `DYLD_LIBRARY_PATH` on macOS), and `llama-server[.exe]` is found in
OS-specific system installation locations when it is not on PATH.

Hermetic: fake binaries, fake subprocess, fake HTTP; no binary is executed and
no GPU is touched.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from outfall.core.runners import llamacpp as llamacpp_mod
from outfall.core.runners.llamacpp import (
    LlamaCppRunner,
    build_child_env,
    runtime_library_dirs,
    system_binary_hints,
)

# ---------------------------------------------------------------------------
# runtime library directory discovery
# ---------------------------------------------------------------------------


def test_runtime_library_dirs_prepends_binary_dir_and_subdirs(tmp_path: Path) -> None:
    tree = tmp_path / "llama-b13710"
    bindir = tree / "bin"
    bindir.mkdir(parents=True)
    binary = bindir / "llama-server"
    binary.write_text("#!/bin/sh\n")
    libdir = tree / "lib"
    libdir.mkdir()
    (libdir / "libggml-cuda.so").write_text("x")
    (tree / "unrelated").mkdir()
    (tree / "unrelated" / "notes.txt").write_text("ignore")

    dirs = runtime_library_dirs(str(binary))
    assert dirs[0] == str(bindir)
    assert str(libdir) in dirs
    assert str(tree / "unrelated") not in dirs


def test_runtime_library_dirs_finds_dll_and_cudart_in_subdirectory(tmp_path: Path) -> None:
    tree = tmp_path / "llama-win"
    tree.mkdir()
    binary = tree / "llama-server.exe"
    binary.write_text("")
    (tree / "ggml-cpu.dll").write_text("")
    nested = tree / "cudart"
    nested.mkdir()
    (nested / "cudart64_12.dll").write_text("")

    dirs = runtime_library_dirs(str(binary))
    assert dirs[0] == str(tree)
    assert str(nested) in dirs


def test_runtime_library_dirs_ignores_unrelated_dirs_and_missing_binary(tmp_path: Path) -> None:
    tree = tmp_path / "sys"
    (tree / "bin").mkdir(parents=True)
    binary = tree / "bin" / "llama-server"
    binary.write_text("#!/bin/sh\n")
    (tree / "bin" / "python3").write_text("")
    (tree / "lib").mkdir()
    (tree / "lib" / "libssl.so").write_text("")

    dirs = runtime_library_dirs(str(binary))
    assert dirs == [str(tree / "bin")]
    assert runtime_library_dirs(str(tmp_path / "absent" / "llama-server")) == []
    assert runtime_library_dirs("") == []


def test_runtime_library_dirs_scan_is_depth_bounded(tmp_path: Path) -> None:
    tree = tmp_path / "deep"
    (tree / "a" / "b" / "c").mkdir(parents=True)
    binary = tree / "llama-server"
    binary.write_text("#!/bin/sh\n")
    deep = tree / "a" / "b" / "c"
    (deep / "libggml-vulkan.so").write_text("")

    dirs = runtime_library_dirs(str(binary))
    assert str(deep) not in dirs


# ---------------------------------------------------------------------------
# child environment per OS
# ---------------------------------------------------------------------------


def _tree_with_library(tmp_path: Path, name: str = "libggml-cuda.so") -> Path:
    tree = tmp_path / "llama-tree"
    tree.mkdir()
    binary = tree / "llama-server"
    binary.write_text("#!/bin/sh\n")
    libdir = tree / "lib"
    libdir.mkdir()
    (libdir / name).write_text("x")
    return binary


@pytest.mark.parametrize(
    ("system", "var", "sep"),
    [
        ("Linux", "LD_LIBRARY_PATH", ":"),
        ("Darwin", "DYLD_LIBRARY_PATH", ":"),
        ("Windows", "PATH", ";"),
        ("windows", "PATH", ";"),
        ("nt", "PATH", ";"),
    ],
)
def test_build_child_env_prepends_library_dirs_per_os(
    tmp_path: Path, system: str, var: str, sep: str
) -> None:
    binary = _tree_with_library(tmp_path)
    bindir = str(binary.parent)
    libdir = str(binary.parent / "lib")
    base = {var: f"/existing/one{sep}/existing/two", "KEEP_ME": "1"}

    env = build_child_env(str(binary), base_env=base, system=system)
    parts = env[var].split(sep)
    assert parts[:2] == [bindir, libdir]
    assert parts[2:] == ["/existing/one", "/existing/two"]
    assert env["KEEP_ME"] == "1"
    # The caller's mapping is not mutated.
    assert base[var] == f"/existing/one{sep}/existing/two"


@pytest.mark.parametrize(
    ("system", "var", "sep"),
    [
        ("Linux", "LD_LIBRARY_PATH", ":"),
        ("Darwin", "DYLD_LIBRARY_PATH", ":"),
        ("Windows", "PATH", ";"),
        ("windows", "PATH", ";"),
        ("nt", "PATH", ";"),
    ],
)
def test_build_child_env_dedupes_existing_and_repeated_dirs(
    tmp_path: Path, system: str, var: str, sep: str
) -> None:
    binary = _tree_with_library(tmp_path)
    bindir = str(binary.parent)
    libdir = str(binary.parent / "lib")
    base = {var: f"{libdir}{sep}{bindir}{sep}/other{sep}/other"}

    env = build_child_env(str(binary), base_env=base, system=system)
    parts = env[var].split(sep)
    assert parts == [bindir, libdir, "/other"]


@pytest.mark.parametrize("system", ["Windows", "windows", "nt", "NT"])
def test_build_child_env_dedupes_windows_path_case_insensitively(
    tmp_path: Path, system: str
) -> None:
    binary = _tree_with_library(tmp_path, name="ggml-cuda.dll")
    bindir = str(binary.parent)
    base = {"PATH": f"{bindir.upper()};/other"}

    env = build_child_env(str(binary), base_env=base, system=system)
    parts = env["PATH"].split(";")
    assert parts[0] == bindir
    assert len([p for p in parts if p.lower() == bindir.lower()]) == 1
    assert "/other" in parts


def test_build_child_env_leaves_env_unchanged_when_no_tree(tmp_path: Path) -> None:
    base = {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/opt/lib"}
    env = build_child_env(str(tmp_path / "absent" / "llama-server"), base_env=base, system="Linux")
    assert env == base


# ---------------------------------------------------------------------------
# start(): env is passed to the subprocess across OSes
# ---------------------------------------------------------------------------


class _FakeProc:
    returncode: int | None = None

    def terminate(self) -> None:
        self.returncode = 0

    async def wait(self) -> int:
        return 0


def _runner_with_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[LlamaCppRunner, list[tuple[tuple[str, ...], dict[str, Any]]], httpx.AsyncClient]:
    tree = tmp_path / "llama-tree"
    tree.mkdir()
    binary = tree / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    (tree / "libggml-cuda.so").write_text("x")
    models = tmp_path / "models"
    models.mkdir()
    (models / "m.gguf").write_bytes(b"GGUF")

    captured: list[tuple[tuple[str, ...], dict[str, Any]]] = []
    proc = _FakeProc()

    async def fake_exec(*args: Any, **kwargs: Any) -> _FakeProc:
        captured.append((tuple(str(a) for a in args), kwargs))
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/completions":
            return httpx.Response(200, json={"choices": [{"text": "1", "finish_reason": "length"}]})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runner = LlamaCppRunner(str(models), binary_hint=str(binary), http=client)
    return runner, captured, client


@pytest.mark.parametrize(
    ("system", "var"),
    [
        ("Linux", "LD_LIBRARY_PATH"),
        ("Darwin", "DYLD_LIBRARY_PATH"),
        ("Windows", "PATH"),
    ],
)
def test_start_passes_loader_env_to_the_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    var: str,
) -> None:
    runner, captured, client = _runner_with_capture(tmp_path, monkeypatch)
    monkeypatch.setattr(llamacpp_mod.platform, "system", lambda: system)
    if var != "PATH":
        monkeypatch.setenv(var, "/preset/lib")

    async def run() -> None:
        try:
            ok = await runner.start(
                str(tmp_path / "models" / "m.gguf"), port=8899, n_ctx=4096, n_gpu_layers=-1
            )
            assert ok is True
            await runner.stop()
        finally:
            await client.aclose()

    asyncio.run(run())
    assert len(captured) == 1
    args, kwargs = captured[0]
    assert args[0] == str(tmp_path / "llama-tree" / "llama-server")
    assert kwargs.get("start_new_session") is True
    env = kwargs.get("env")
    assert isinstance(env, dict)
    parts = env[var].split(";" if system == "Windows" else ":")
    assert parts[0] == str(tmp_path / "llama-tree")
    assert str(tmp_path / "llama-tree") in parts
    if var != "PATH":
        assert "/preset/lib" in parts


# ---------------------------------------------------------------------------
# OS-aware system binary hints
# ---------------------------------------------------------------------------


def test_system_binary_hints_windows_cover_winget_chocolatey_program_files() -> None:
    hints = system_binary_hints(
        system="Windows",
        env={
            "ProgramFiles": r"C:\Program Files",
            "ProgramData": r"C:\ProgramData",
            "LOCALAPPDATA": r"C:\Users\dev\AppData\Local",
        },
    )
    assert any(h.lower().endswith("llama-server.exe") for h in hints)
    assert any("Program Files" in h and "llama.cpp" in h for h in hints)
    assert any("chocolatey" in h.lower() for h in hints)
    assert any("WinGet" in h and h.lower().endswith("llama-server.exe") for h in hints)


def test_system_binary_hints_macos_and_linux() -> None:
    mac = system_binary_hints(system="Darwin", env={})
    assert "/opt/homebrew/bin/llama-server" in mac
    assert "/usr/local/bin/llama-server" in mac

    linux = system_binary_hints(system="Linux", env={})
    assert "/usr/local/bin/llama-server" in linux
    assert "/usr/bin/llama-server" in linux


def test_runner_finds_a_binary_from_an_injected_system_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("OUTFALL_LLAMACPP_BIN", raising=False)
    monkeypatch.setenv("OUTFALL_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(llamacpp_mod.shutil, "which", lambda *a, **k: None)
    hinted = tmp_path / "Program Files" / "llama.cpp" / "llama-server.exe"
    hinted.parent.mkdir(parents=True)
    hinted.write_text("")
    monkeypatch.setattr(llamacpp_mod, "system_binary_hints", lambda **_: (str(hinted),))

    runner = LlamaCppRunner(str(tmp_path / "models"))
    assert runner.binary == str(hinted)


def test_env_override_and_path_still_beat_system_hints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OUTFALL_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("OUTFALL_LLAMACPP_BIN", raising=False)
    hinted = tmp_path / "hint-llama-server"
    hinted.write_text("")
    monkeypatch.setattr(llamacpp_mod, "system_binary_hints", lambda **_: (str(hinted),))

    on_path = tmp_path / "path-llama-server"
    on_path.write_text("")
    monkeypatch.setattr(
        llamacpp_mod.shutil,
        "which",
        lambda name, *a, **k: str(on_path) if name == "llama-server" else None,
    )
    runner = LlamaCppRunner(str(tmp_path / "models"))
    assert runner.binary == str(on_path)

    theirs = tmp_path / "env-llama-server"
    theirs.write_text("")
    monkeypatch.setenv("OUTFALL_LLAMACPP_BIN", str(theirs))
    runner = LlamaCppRunner(str(tmp_path / "models"))
    assert runner.binary == str(theirs)


# ---------------------------------------------------------------------------
# launch diagnostics: the last log line rides on the failure
# ---------------------------------------------------------------------------


def _launch_tree(tmp_path: Path) -> tuple[Path, Path]:
    models = tmp_path / "models"
    models.mkdir()
    model = models / "m.gguf"
    model.write_bytes(b"GGUF")
    binary = tmp_path / "llama-server"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    return models, model


def test_start_health_timeout_includes_last_log_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, model = _launch_tree(tmp_path)
    log = models / "llama-server-8899.log"
    log.write_text("loading model\nCUDA error: no kernel image is available\n", encoding="utf-8")

    class _Proc:
        returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            return 0

    async def fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        return _Proc()

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(llamacpp_mod.asyncio, "sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(500, text="not ready")
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runner = LlamaCppRunner(str(models), binary_hint=str(tmp_path / "llama-server"), http=client)

    async def run() -> bool:
        try:
            return await runner.start(str(model), port=8899, n_ctx=4096, n_gpu_layers=0)
        finally:
            await client.aclose()

    assert asyncio.run(run()) is False
    assert runner.last_error is not None
    assert "within 30s" in runner.last_error
    assert "Last log: CUDA error: no kernel image is available" in runner.last_error


def test_start_immediate_exit_includes_last_log_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, model = _launch_tree(tmp_path)
    log = models / "llama-server-8899.log"
    log.write_text("first line\nillegal instruction\n", encoding="utf-8")

    class _Proc:
        returncode = -4

        def terminate(self) -> None:
            pass

        async def wait(self) -> int:
            return -4

    async def fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        return _Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    runner = LlamaCppRunner(str(models), binary_hint=str(tmp_path / "llama-server"), http=client)

    async def run() -> bool:
        try:
            return await runner.start(str(model), port=8899, n_ctx=4096, n_gpu_layers=0)
        finally:
            await client.aclose()

    assert asyncio.run(run()) is False
    assert runner.last_error is not None
    assert "exited immediately (code -4)" in runner.last_error
    assert "Last log: illegal instruction" in runner.last_error
    assert "first line" not in runner.last_error


def test_start_probe_failure_includes_last_log_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models, model = _launch_tree(tmp_path)
    log = models / "llama-server-8899.log"
    log.write_text("startup\nmodel not generating\n", encoding="utf-8")

    class _Proc:
        returncode = None

        def terminate(self) -> None:
            self.returncode = 0

        async def wait(self) -> int:
            return 0

    async def fake_exec(*args: Any, **kwargs: Any) -> _Proc:
        return _Proc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/completions":
            return httpx.Response(200, json={"choices": []})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    runner = LlamaCppRunner(str(models), binary_hint=str(tmp_path / "llama-server"), http=client)

    async def run() -> bool:
        try:
            return await runner.start(str(model), port=8899, n_ctx=4096, n_gpu_layers=0)
        finally:
            await client.aclose()

    assert asyncio.run(run()) is False
    assert runner.last_error is not None
    assert "not generating" in runner.last_error
    assert "Last log: model not generating" in runner.last_error


def test_tail_log_is_bounded_and_log_hint_skips_trailing_blank_lines(
    tmp_path: Path,
) -> None:
    models, _model = _launch_tree(tmp_path)
    log = models / "llama-server-8899.log"
    huge_first = "EARLY-LINE " + ("x" * (400 * 1024)) + "\n"
    log.write_text(
        huge_first + "kept line\n\n   \n",
        encoding="utf-8",
    )
    runner = LlamaCppRunner(str(models), binary_hint=str(tmp_path / "llama-server"))
    runner.log_path = str(log)
    tail = runner.tail_log(10)
    assert "kept line" in tail
    assert not any("EARLY-LINE" in line for line in tail)
    assert runner._log_hint() == " Last log: kept line"

    long_line = "L" * 500
    log.write_text(long_line + "\n", encoding="utf-8")
    hint = runner._log_hint()
    assert hint.startswith(" Last log: ") and len(hint) <= len(" Last log: ") + 300
