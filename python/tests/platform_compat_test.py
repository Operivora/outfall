"""Windows-compatibility regressions (platform probes and process signals)."""

from __future__ import annotations

import builtins
import os
import signal
from typing import Any

import pytest

from outfall.core.runners import hardware
from outfall.core.runners.vllm import VllmRunner
from outfall.privacy import generalise


def test_mem_gb_does_not_depend_on_proc_meminfo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no /proc/meminfo; the probe must still report real RAM."""
    real_open = builtins.open

    def fake_open(path: Any, *args: Any, **kwargs: Any) -> Any:
        if str(path) == "/proc/meminfo":
            raise OSError("no /proc on this platform")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert hardware._mem_gb() > 0


def test_cpu_cores_without_sched_getaffinity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no os.sched_getaffinity; the probe must fall back to cpu_count."""
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert hardware._cpu_cores() == 12


def test_cpu_cores_uses_sched_getaffinity_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {1, 2, 3}, raising=False)
    assert hardware._cpu_cores() == 3


def test_vllm_signal_falls_back_without_process_groups(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no os.killpg/getpgid: stop must use proc.terminate()."""
    called: list[str] = []

    class Proc:
        pid = 4242

        def terminate(self) -> None:
            called.append("terminate")

        def kill(self) -> None:
            called.append("kill")

    monkeypatch.delattr(os, "killpg", raising=False)
    monkeypatch.delattr(os, "getpgid", raising=False)
    VllmRunner._signal(Proc(), signal.SIGTERM)  # type: ignore[arg-type]
    assert called == ["terminate"]


def test_machine_identifiers_without_getuid(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows has no os.getuid()/pwd: identity collection must not crash."""
    monkeypatch.delattr(os, "getuid", raising=False)
    names = generalise.machine_identifiers([])
    assert isinstance(names, list)


def test_kill_finds_serve_processes_from_windows_cim(monkeypatch: pytest.MonkeyPatch) -> None:
    """`outfall kill` must find gateways on Windows where /proc does not exist."""
    from outfall.cli import kill

    monkeypatch.setattr(kill.os, "name", "nt")
    monkeypatch.setattr(
        kill,
        "_windows_processes",
        lambda: [
            (111, ["C:\\Python\\python.exe", "-m", "outfall.cli", "serve", "--port", "8787"]),
            (222, ["C:\\venv\\Scripts\\outfall.exe", "serve", "--port", "8788"]),
            (333, ["C:\\venv\\Scripts\\outfall.exe", "chat", "hello"]),
            (os.getpid(), ["outfall.exe", "serve"]),
        ],
    )
    assert kill.find_serve_pids() == [111, 222]


def test_serve_address_in_use_detects_windows_message() -> None:
    from outfall.cli.serve import _is_address_in_use

    assert _is_address_in_use(
        "gateway could not bind 127.0.0.1:8787: [WinError 10048] "
        "Only one usage of each socket address (protocol/network address/port) "
        "is normally permitted"
    )
    assert _is_address_in_use("OSError: [Errno 98] Address already in use")


def test_default_config_records_usage() -> None:
    """A fresh init-written config must write the request log, or usage is 0."""
    from outfall.core.config import _defaults

    assert _defaults()["requestLog"]["enabled"] is True


def test_kill_detection_requires_entry_point_on_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    import pathlib

    from outfall.cli import kill

    monkeypatch.setattr(kill, "Path", pathlib.PureWindowsPath)
    assert not kill._looks_like_serve([r"C:\Program Files\vim\vim.exe", "outfall", "serve"])
    assert not kill._looks_like_serve([r"C:\Python\python.exe", r"C:\u\outfall_monitor.py", "serve"])
    assert kill._looks_like_serve(
        [
            r"C:\bundle\outfall-0.5.0\python\.venv\Scripts\python.exe",
            r"C:\bundle\outfall-0.5.0\python\.venv\Scripts\outfall.exe",
            "serve",
        ]
    )
    assert kill._looks_like_serve([r"C:\bundle\outfall.exe", "serve"])
