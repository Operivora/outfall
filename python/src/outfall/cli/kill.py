"""Port of `src/cli/kill.ts` — stop running `outfall serve` instances."""

from __future__ import annotations

import os
import time
from pathlib import Path

PROC = Path("/proc")

#: Windows has no /proc: the last command-line lookup from CIM/PowerShell.
_WIN_CMDLINES: dict[int, str] = {}


def _cmdline(pid: int) -> str:
    try:
        return (PROC / str(pid) / "cmdline").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return _WIN_CMDLINES.get(pid, "")


def _basename(a: str) -> str:
    """Final path component for POSIX or Windows-style paths, on any platform.

    A Windows CommandLine seen on Linux (or a test fixture) has backslashes;
    PosixPath.name does not split those, so normalise both separators.
    """
    return a.replace("\\", "/").rsplit("/", 1)[-1]


def _is_bin(a: str) -> bool:
    """True when a token names an outfall entry point.

    `outfall`, `outfall.exe`, `outfall.cli` (python `-m`) — not every script
    whose name happens to begin with "outfall" (e.g. `outfall_monitor.py`).
    """
    name = _basename(a)
    return name == "outfall" or name.startswith("outfall.")


def _serve_at(argv: list[str], i: int) -> bool:
    return i + 1 < len(argv) and _is_bin(argv[i]) and argv[i + 1] == "serve"


def _looks_like_serve(argv: list[str]) -> bool:
    """True when argv is an `outfall serve` process (the only thing kill stops).

    Only an entry-point position counts, never a string appearing somewhere in
    someone else's arguments:
    - `outfall serve` / `outfall.exe serve` (argv[0] is the entry point);
    - `python .../outfall serve`, `python -m outfall.cli serve` (argv[0] is a
      python interpreter and the next tokens name outfall then `serve`);
    - `uv run outfall serve` (argv[0] is uv, and the entry+serve pair is in the
      first wrapper positions).
    """
    if not argv:
        return False
    first = _basename(argv[0])
    if _is_bin(argv[0]):
        return len(argv) > 1 and argv[1] == "serve"
    if first.startswith("python"):
        if len(argv) > 2 and _is_bin(argv[1]) and argv[2] == "serve":
            return True
        # `python -m outfall.cli serve`
        return len(argv) > 3 and argv[1] == "-m" and _is_bin(argv[2]) and argv[3] == "serve"
    if first in ("uv", "uv.exe"):
        return any(_serve_at(argv, i) for i in range(1, min(len(argv) - 1, 5)))
    return False


def _display_label(pid: int) -> str:
    """A safe line label for one process: pid (and executable basename), no args.

    Windows' CIM CommandLine is the whole combined line and includes
    `--api-key`/`--llm-key` values; only the pid is shown. On POSIX
    `/proc/<pid>/cmdline` is NUL-separated, so token 0 is just the executable.
    """
    if os.name == "nt" or pid in _WIN_CMDLINES:
        return str(pid)
    first = _cmdline(pid).split("\0")[0]
    if not first:
        return str(pid)
    return f"{pid} ({_basename(first)})"


def _windows_processes() -> list[tuple[int, list[str]]]:
    """[(pid, argv)] on Windows via CIM (PowerShell); [] when it cannot answer."""
    import json
    import shlex
    import shutil
    import subprocess

    shell = shutil.which("powershell") or shutil.which("pwsh")
    if not shell:
        return []
    script = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine } | "
        "Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    )
    try:
        res = subprocess.run(
            [shell, "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    try:
        data = json.loads(res.stdout or "[]")
    except ValueError:
        return []
    if isinstance(data, dict):
        data = [data]
    out: list[tuple[int, list[str]]] = []
    for row in data:
        try:
            pid = int(row.get("ProcessId"))
        except (TypeError, ValueError):
            continue
        raw = str(row.get("CommandLine") or "")
        if not raw:
            continue
        _WIN_CMDLINES[pid] = raw
        try:
            argv = [part.strip('"') for part in shlex.split(raw, posix=False)]
        except ValueError:
            # One malformed CommandLine (unbalanced quote) must not abort the
            # scan of every other process; the raw line is still cached so the
            # pid could be shown, but it has no usable argv.
            continue
        out.append((pid, argv))
    return out


def _proc_processes() -> list[tuple[int, list[str]]]:
    out: list[tuple[int, list[str]]] = []
    try:
        entries = os.listdir(PROC)
    except OSError:
        return out
    for e in entries:
        if not e.isdigit():
            continue
        pid = int(e)
        argv = [a for a in _cmdline(pid).split("\0") if a]
        if argv:
            out.append((pid, argv))
    return out


def _is_alive(pid: int) -> bool:
    if os.name == "nt":
        # os.kill(pid, 0) is NOT a probe on Windows (it terminates the process).
        try:
            import ctypes

            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return True
            kernel32 = windll.kernel32
            # Set explicit signatures: the default ctypes restype is a 32-bit
            # int, which truncates a 64-bit HANDLE on Windows.
            kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            kernel32.GetExitCodeProcess.restype = ctypes.c_int
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = ctypes.c_int
            handle = kernel32.OpenProcess(0x1000, 0, pid)  # QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = ctypes.c_uint32()
                if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return False
                return code.value == 259  # STILL_ACTIVE
            finally:
                kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001
            return True
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = (PROC / str(pid) / "stat").read_text(encoding="utf-8", errors="replace")
        state = stat[stat.rfind(")") + 1 :].lstrip()[:1]
        return state != "Z"
    except OSError:
        return True


def find_serve_pids() -> list[int]:
    procs = _windows_processes() if os.name == "nt" else _proc_processes()
    me = os.getpid()
    return sorted(pid for pid, argv in procs if pid != me and _looks_like_serve(argv))


def _signal(pid: int, sig: int) -> bool:
    try:
        os.kill(pid, sig)
        return True
    except OSError:
        return False


async def main(args: list[str]) -> None:
    force = "--force" in args or "-9" in args
    pids = find_serve_pids()

    if not pids:
        print("[outfall] no serve instance is running")
        return

    shown = [_display_label(pid) for pid in pids]

    if force:
        killed = [pid for pid in pids if _signal(pid, 9)]
        print(f"[outfall] force-killed {len(killed)} instance(s):")
        for line in shown:
            print(f"  {line}")
        return

    term = [pid for pid in pids if _signal(pid, 15)]
    stuck: list[int] = []
    deadline = time.monotonic() + 2.0
    alive = set(term)
    while alive and time.monotonic() < deadline:
        alive = {pid for pid in alive if _is_alive(pid)}
        if alive:
            time.sleep(0.05)
    stuck = list(alive)
    for pid in stuck:
        _signal(pid, 9)

    stopped = len(term)
    print(f"[outfall] stopped {stopped} of {len(pids)} instance(s):")
    for line in shown:
        print(f"  {line}")
    if stuck:
        print(f"[outfall]   ({len(stuck)} did not exit on SIGTERM — escalated to SIGKILL)")


__all__ = ["find_serve_pids", "main"]
