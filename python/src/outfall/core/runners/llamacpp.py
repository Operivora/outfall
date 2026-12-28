"""llama.cpp runner driver — direct GGUF control.

Scans a models directory for .gguf files, downloads models from HuggingFace
with progress, and manages a `llama-server` subprocess with hardware-derived
flags. The spawned server speaks OpenAI-compatible HTTP on a managed port, and
the router consumes its `/v1/completions` through the `completions` local
provider — not the chat endpoint, which would template the tools block
(docs/WORKER-CONTRACT.md §3).
"""

from __future__ import annotations

import asyncio
import ipaddress
import math
import ntpath
import os
import platform
import re
import shutil
import socket
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from urllib.parse import urlparse

import httpx

from outfall.contracts.types import DEFAULT_WORKER_PORT
from outfall.core.runners.context_plan import normalize_kv_cache_type

DEFAULT_PORT = DEFAULT_WORKER_PORT
_QUANT_RE = re.compile(r"(q\d+_[a-z0-9_]+|iq\d+_[a-z0-9_]+|f16|f32|bf16)", re.IGNORECASE)

#: Bounds for the runtime library scan beside the binary. Real release trees
#: are shallow (binary dir, sometimes a `lib/`), and a system install's dir can
#: hold thousands of unrelated entries — so the walk is depth- and count-capped.
_MAX_LIBRARY_SCAN_DEPTH = 2
_MAX_LIBRARY_SCAN_ENTRIES = 2000
#: Most directories prepended to one loader variable; keeps the child env small.
_MAX_ENV_DIRS = 8
#: Bytes read from the end of a llama-server log. Launch diagnostics and the
#: dashboard tail only ever need the last lines; a multi-GB runaway log must
#: not be read into memory whole.
_MAX_LOG_TAIL_BYTES = 256 * 1024


def _is_runtime_library(filename: str) -> bool:
    """A file the llama.cpp loader needs beside the binary on any OS.

    Linux/macOS backend and CUDA runtime libraries (`libggml-*.so*`,
    `libcudart*.so*`, `libcublas*`, `ggml-*.dylib`), and Windows DLLs (any
    `*.dll`, which covers `ggml-*.dll` and the cudart/cublas DLLs).
    """
    low = filename.lower()
    if low.endswith(".dll"):
        return True
    if low.startswith(("libggml", "ggml-", "libcudart", "cudart", "libcublas", "cublas")):
        return True
    return "ggml" in low and (".so" in low or low.endswith(".dylib"))


def _dir_has_runtime_library(directory: str) -> bool:
    try:
        with os.scandir(directory) as entries:
            for index, entry in enumerate(entries):
                if index >= _MAX_LIBRARY_SCAN_ENTRIES:
                    return False
                if entry.is_file() and _is_runtime_library(entry.name):
                    return True
    except OSError:
        return False
    return False


def runtime_library_dirs(binary: str) -> list[str]:
    """Directories under the binary's tree that hold its runtime libraries.

    The binary's own directory is always first (that is where release archives,
    companion CUDA runtimes and Windows DLLs land). Subdirectories of that tree
    up to a small depth are scanned for `libggml-*`/`ggml-*`/`libcudart*`/
    `libcublas*`/`*.dll` files, and a sibling `lib/`/`lib64/` is included when
    the binary lives in a `bin/` directory. Deterministic, bounded, no writes.
    """
    if not binary or not isinstance(binary, str):
        return []
    binary_dir = os.path.dirname(os.path.abspath(binary))
    if not os.path.isdir(binary_dir):
        return []
    dirs: list[str] = []
    seen: set[str] = set()

    def add(directory: str) -> None:
        real = os.path.realpath(directory)
        if real not in seen:
            seen.add(real)
            dirs.append(directory)

    add(binary_dir)
    scanned = 0
    base_depth = binary_dir.rstrip(os.sep).count(os.sep)
    for dirpath, dirnames, filenames in os.walk(binary_dir):
        dirnames.sort()
        depth = dirpath.rstrip(os.sep).count(os.sep) - base_depth
        if depth >= _MAX_LIBRARY_SCAN_DEPTH:
            dirnames[:] = []
        for name in filenames:
            scanned += 1
            if scanned > _MAX_LIBRARY_SCAN_ENTRIES:
                dirnames[:] = []
                break
            if _is_runtime_library(name):
                add(dirpath)
                break
        if scanned > _MAX_LIBRARY_SCAN_ENTRIES:
            break
    if os.path.basename(binary_dir).lower() == "bin":
        parent = os.path.dirname(binary_dir)
        for sibling in ("lib", "lib64"):
            candidate = os.path.join(parent, sibling)
            if os.path.isdir(candidate) and _dir_has_runtime_library(candidate):
                add(candidate)
    return dirs[:_MAX_ENV_DIRS]


def _is_windows_system(system: str) -> bool:
    """True for `Windows`, `windows*`, and `nt` (os.name form), any case."""
    name = system.strip().lower()
    return name == "nt" or name.startswith("win")


def _is_macos_system(system: str) -> bool:
    """True for `Darwin`, `macOS`/`macos`, `osx`, any case."""
    return system.strip().lower() in ("darwin", "macos", "osx")


def _library_path_env(system: str) -> tuple[str, str]:
    """(env var, separator) the dynamic loader reads on `system`."""
    if _is_windows_system(system):
        return "PATH", ";"
    if _is_macos_system(system):
        return "DYLD_LIBRARY_PATH", ":"
    return "LD_LIBRARY_PATH", ":"


def build_child_env(
    binary: str,
    *,
    base_env: Mapping[str, str] | None = None,
    system: str | None = None,
) -> dict[str, str]:
    """Environment for the spawned `llama-server` with its library dirs first.

    Prepends the binary directory and any runtime library directories found in
    its tree to the OS loader variable — `PATH` on Windows, `LD_LIBRARY_PATH`
    on Linux, `DYLD_LIBRARY_PATH` on macOS — preserving existing entries,
    deduplicating, and bounding the count. Existing values and the rest of the
    environment are copied unchanged; no secrets are read or added.
    """
    env = dict(os.environ if base_env is None else base_env)
    if system is None:
        system = platform.system() or ("Windows" if os.name == "nt" else "Linux")
    var, sep = _library_path_env(system)
    dirs = runtime_library_dirs(binary)
    if not dirs:
        return env
    raw_existing = env.get(var, "")
    existing = [part for part in raw_existing.split(sep) if part]
    # Same Windows detection as `_library_path_env` (`nt` included), so the
    # PATH-style separator and the case-insensitive dedupe always agree.
    casefold = _is_windows_system(system)
    merged: list[str] = []
    seen: set[str] = set()
    for directory in [*dirs, *existing]:
        key = directory.rstrip("/\\")
        if casefold:
            key = key.lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(directory)
    env[var] = sep.join(merged)
    return env


def system_binary_hints(
    *, system: str | None = None, env: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """OS-specific system install locations for `llama-server`.

    Consulted after `OUTFALL_LLAMACPP_BIN` and PATH so a user-managed runtime
    keeps precedence. Covers package managers whose bin directory a GUI
    process's PATH often lacks: winget/chocolatey/Program Files on Windows
    (`llama-server.exe`), Homebrew/MacPorts on macOS, and the standard
    `/usr/local/bin` + `/usr/bin` locations on Linux.
    """
    sysname = system if system is not None else platform.system() or ""
    environ: Mapping[str, str] = os.environ if env is None else env
    if _is_windows_system(sysname) or (system is None and os.name == "nt"):
        program_files = (
            environ.get("ProgramFiles")
            or environ.get("PROGRAMFILES")
            or r"C:\Program Files"
        )
        program_files_x86 = (
            environ.get("ProgramFiles(x86)")
            or environ.get("PROGRAMFILES(X86)")
            or r"C:\Program Files (x86)"
        )
        program_data = (
            environ.get("ProgramData") or environ.get("PROGRAMDATA") or r"C:\ProgramData"
        )
        local_app_data = environ.get("LOCALAPPDATA") or ntpath.join(
            os.path.expanduser("~"), "AppData", "Local"
        )
        return (
            ntpath.join(program_files, "llama.cpp", "llama-server.exe"),
            ntpath.join(
                program_files, "llama.cpp", "build", "bin", "Release", "llama-server.exe"
            ),
            ntpath.join(program_files_x86, "llama.cpp", "llama-server.exe"),
            ntpath.join(program_data, "chocolatey", "bin", "llama-server.exe"),
            ntpath.join(
                program_data, "chocolatey", "lib", "llama.cpp", "tools", "llama-server.exe"
            ),
            ntpath.join(local_app_data, "Microsoft", "WinGet", "Links", "llama-server.exe"),
        )
    if _is_macos_system(sysname):
        return (
            "/opt/homebrew/bin/llama-server",
            "/usr/local/bin/llama-server",
            "/opt/local/bin/llama-server",
        )
    return (
        "/usr/local/bin/llama-server",
        "/usr/bin/llama-server",
        "/home/linuxbrew/.linuxbrew/bin/llama-server",
    )

#: llama.cpp's load log line that proves layers went to the GPU, e.g.
#: `load_tensors: offloaded 41/41 layers to GPU`.
_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers?\s+to\s+GPU", re.IGNORECASE)
_OFFLOADING_RE = re.compile(r"offloading\s+(\d+)\s+repeating\s+layers?\s+to\s+GPU", re.IGNORECASE)
_GPU_INIT_RE = re.compile(
    r"\b(?:CUDA\d+|Vulkan\d+|MTL\d+|Metal)\b.*\b(?:model buffer|device|offload|init)\b",
    re.IGNORECASE,
)


def parse_device_use(log_text: str) -> bool | None:
    """Did llama-server actually offload layers to the GPU, per its own log?

    Returns True when the log shows offload/GPU buffers, False when it shows
    zero offloaded layers, and None when the log says nothing either way. Pure,
    so the device-use proof is testable without a server.
    """
    if not log_text:
        return None
    matches = _OFFLOAD_RE.findall(log_text)
    if matches:
        offloaded = max(int(num) for num, _total in matches)
        return offloaded > 0
    offloading = [int(n) for n in _OFFLOADING_RE.findall(log_text)]
    if offloading:
        return max(offloading) > 0
    if _GPU_INIT_RE.search(log_text):
        return True
    return None


def device_use_from_props(props: object) -> bool | None:
    """Device evidence from llama-server `GET /props`, when the build reports it."""
    if not isinstance(props, dict):
        return None
    for key in ("n_gpu_layers", "nGpuLayers"):
        value = props.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return value > 0
    settings = props.get("default_generation_settings")
    if isinstance(settings, dict):
        value = settings.get("n_gpu_layers")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            return value > 0
    devices = props.get("devices")
    if isinstance(devices, list):
        return len(devices) > 0
    if isinstance(devices, str) and devices.strip():
        return True
    return None

# Model downloads are large but not unbounded. 64 GiB is far beyond any real
# GGUF and stops a malicious or misconfigured URL from filling the disk.
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024 * 1024
MAX_REDIRECTS = 5


def _is_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """True for addresses that must never be fetched from a user-supplied URL.

    Covers loopback, private and link-local ranges, and the cloud metadata
    endpoint. `is_private`/`is_link_local` catch the RFC1918 and 169.254 ranges;
    the metadata address is listed explicitly because some resolvers classify it
    oddly and because it is the single highest-value SSRF target.
    """
    if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_reserved or ip.is_multicast:
        return True
    if ip.is_unspecified:
        return True
    return str(ip) in {"169.254.169.254", "fd00:ec2::254"}


def validate_download_url(url: str) -> str | None:
    """Return an error string if `url` is unsafe to fetch, else None.

    A model download is a server-side fetch of a user-supplied URL, reachable
    from `POST /api/models/download-url`. Without checks that is a request
    forgery primitive: the gateway could be pointed at loopback, at anything on
    a private network, or at a cloud metadata endpoint to steal instance
    credentials.

    Only the scheme and a public address are accepted. Redirects are *not*
    followed blindly — each hop is re-checked by the caller, because a public
    URL that 302s to `http://169.254.169.254/` is the standard way around a
    naive host check.
    """
    try:
        parsed = urlparse(url)
    except ValueError:
        return "malformed URL"

    if parsed.scheme not in ("http", "https"):
        return "only http:// and https:// URLs are allowed"
    if not parsed.hostname:
        return "URL has no host"

    host = parsed.hostname.lower().rstrip(".")
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror:
        return f"cannot resolve host {host!r}"

    for info in infos:
        ip_text = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_text)
        except ValueError:
            return f"unparseable address for {host!r}"
        if _is_blocked_ip(ip):
            return f"{host!r} resolves to {ip_text}, which is loopback/private/link-local/metadata"

    return None


class LlamaCppRunner:
    def __init__(
        self,
        models_dir: str,
        binary_hint: str | None = None,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.models_dir = os.path.expanduser(models_dir)
        self._binary_hint = binary_hint
        self._http = http or httpx.AsyncClient(timeout=60)
        self._owns_http = http is None
        self._proc: asyncio.subprocess.Process | None = None
        self._port: int | None = None
        #: Why the last `start()` failed. `start()` returns a bool because
        #: callers branch on it, but "llama-server failed to start" is not an
        #: answer anyone can act on, so the reason is kept here for them.
        self.last_error: str | None = None
        #: Where the last server wrote its output. Kept after the process is
        #: gone, because the interesting case is a server that died: the
        #: dashboard's log tail has to work *after* `running()` is False.
        self.log_path: str | None = None

    # ------------------------------------------------------------------
    # binary + models
    # ------------------------------------------------------------------

    @property
    def binary(self) -> str | None:
        if self._binary_hint and os.path.isfile(self._binary_hint):
            return self._binary_hint
        if self._binary_hint:
            found = shutil.which(self._binary_hint)
            if found:
                return found
        env = os.environ.get("OUTFALL_LLAMACPP_BIN")
        if env:
            return env if os.path.isfile(env) else shutil.which(env)
        for name in ("llama-server", "llama-server.exe"):
            on_path = shutil.which(name)
            if on_path:
                return on_path
        # Package-manager / system locations that are not on a GUI process's
        # PATH (winget/chocolatey, Homebrew, /usr/local/bin).
        for hint in system_binary_hints():
            if os.path.isfile(hint):
                return hint
        # Last: a runtime a previous `outfall init` already acquired and proved.
        #
        # Without this, `init` was the only thing in the product that could see
        # its own work. It calls `use_binary()` on its own runner instance, so
        # the knowledge lived in that one process: a gateway started afterwards
        # looked at the env var and PATH, found nothing, and answered a launch
        # with "no llama-server binary — … or run `outfall init` to fetch the
        # pinned build" to a user who had just run exactly that. Measured on a
        # Colab T4, where `init` had cached a working binary two commands
        # earlier.
        #
        # Imported here rather than at module scope: `llama_release` imports
        # httpx, and this runner is constructed in paths that must stay light.
        from outfall.core.runners import llama_release

        cache = llama_release.runtime_dir()
        if os.path.isdir(cache):
            return llama_release.find_server_binary(cache)
        return None

    def use_binary(self, path: str) -> None:
        """Adopt a binary the acquisition layer has already proved.

        A plain setter rather than a constructor argument because acquisition
        happens after the runner exists — `outfall init` and the dashboard both
        hand one over at runtime.
        """
        self._binary_hint = path

    def list_models(self) -> list[dict]:
        out: list[dict] = []
        try:
            files = sorted(os.listdir(self.models_dir))
        except OSError:
            return out
        for f in files:
            if not f.lower().endswith(".gguf"):
                continue
            path = os.path.join(self.models_dir, f)
            m = _QUANT_RE.search(f)
            out.append(
                {
                    "id": f,
                    "runner": "llama.cpp",
                    "sizeBytes": os.path.getsize(path) if os.path.isfile(path) else 0,
                    "quant": m.group(1) if m else "",
                    "path": path,
                }
            )
        return out

    def find_model(self, name: str) -> dict | None:
        for m in self.list_models():
            if m["id"] == name or name in str(m["id"]):
                return m
        return None

    # ------------------------------------------------------------------
    # HuggingFace download
    # ------------------------------------------------------------------

    async def download(
        self,
        repo: str,
        file: str,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> str | None:
        """Stream a GGUF from HuggingFace into the models dir. Returns the
        local path or None on failure."""
        url = f"https://huggingface.co/{repo.strip('/')}/resolve/main/{file.strip('/')}"
        return await self.download_url(url, on_progress=on_progress)

    async def download_url(
        self,
        url: str,
        on_progress: Callable[[int, str], None] | None = None,
    ) -> str | None:
        """Stream a direct .gguf HTTP(S) URL into the models dir.

        Redirects are followed manually so every hop is re-validated: a public
        URL that 302s to a private or metadata address is the usual way a
        host-only SSRF check gets bypassed. Size is capped so a hostile or
        misconfigured URL cannot fill the disk.
        """
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            err = validate_download_url(current)
            if err:
                print(f"[outfall] download refused: {err}", file=sys.stderr)
                return None
            try:
                async with self._http.stream("GET", current, follow_redirects=False, timeout=300) as r:
                    if r.status_code in (301, 302, 303, 307, 308):
                        location = r.headers.get("location")
                        if not location:
                            return None
                        current = str(httpx.URL(current).join(location))
                        continue
                    if r.status_code != 200:
                        return None
                    declared = int(r.headers.get("content-length") or 0)
                    if declared and declared > MAX_DOWNLOAD_BYTES:
                        print(
                            f"[outfall] download refused: content-length {declared} exceeds cap",
                            file=sys.stderr,
                        )
                        return None
                    # Named from the URL that was *asked for*, not from
                    # wherever the redirects ended. Hugging Face resolves a
                    # `.gguf` link to a CDN path whose basename is the blob's
                    # SHA-256, so `outfall init` saved the worker as
                    # `a76437bf…ffa0.gguf` and the model library showed 64 hex
                    # characters where a name belongs. It is also the safer
                    # rule: a redirect should not get to choose a filename on
                    # this disk.
                    dest = self._dest_for(url)
                    tmp = f"{dest}.part"
                    written = 0
                    try:
                        with open(tmp, "wb") as f:
                            async for chunk in r.aiter_bytes(1024 * 256):
                                written += len(chunk)
                                if written > MAX_DOWNLOAD_BYTES:
                                    print(
                                        "[outfall] download aborted: size cap exceeded",
                                        file=sys.stderr,
                                    )
                                    Path(tmp).unlink(missing_ok=True)
                                    return None
                                f.write(chunk)
                                if on_progress and declared:
                                    on_progress(
                                        int(written * 100 / declared),
                                        f"{written // (1024 * 1024)} MB",
                                    )
                    except BaseException:
                        Path(tmp).unlink(missing_ok=True)
                        raise
                    if declared and written < declared:
                        Path(tmp).unlink(missing_ok=True)
                        return None
                    os.replace(tmp, dest)
                    return dest
            except httpx.HTTPError as err:
                print(f"[outfall] download failed: {err}", file=sys.stderr)
                return None
        print("[outfall] download refused: too many redirects", file=sys.stderr)
        return None

    def _dest_for(self, url: str) -> str:
        """Filesystem destination derived from the requested URL's path.

        Uses only the basename, so a crafted path cannot traverse out of
        `models_dir`, and the *requested* URL rather than the final hop — see
        `download_url`.
        """
        os.makedirs(self.models_dir, exist_ok=True)
        name = os.path.basename(urlparse(url).path.rstrip("/")) or "model.gguf"
        name = name.replace("\x00", "")
        if not name.lower().endswith(".gguf"):
            name += ".gguf"
        return os.path.join(self.models_dir, name)

    # ------------------------------------------------------------------
    # server lifecycle
    # ------------------------------------------------------------------

    def running(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    def server_url(self) -> str | None:
        return f"http://127.0.0.1:{self._port}" if self._port is not None else None

    def tail_log(self, lines: int = 200) -> list[str]:
        """Tail the log the last `llama-server` wrote.

        When the server is the problem, this is the only evidence — and the
        errors it holds are the ones users cannot otherwise see: a GGUF whose
        rope metadata the build rejects, a model larger than RAM, a port
        already taken. `last_error` names the symptom and already points here
        ("… — see <path>"); reading it from the dashboard beats asking for a
        terminal.
        """
        log = self.log_path
        if not log or not os.path.exists(log):
            return []
        try:
            with open(log, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                start = max(0, size - _MAX_LOG_TAIL_BYTES)
                f.seek(start)
                data = f.read(_MAX_LOG_TAIL_BYTES)
        except OSError:
            return []
        text = data.decode("utf-8", errors="replace")
        if start > 0:
            # Drop the partial first line the seek landed in the middle of.
            newline = text.find("\n")
            text = text[newline + 1 :] if newline != -1 else ""
        return text.splitlines()[-max(1, lines) :]

    @staticmethod
    def free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    async def start(
        self,
        model_path: str,
        port: int | None = None,
        n_ctx: int = 8192,
        n_gpu_layers: int = -1,
        *,
        kv_cache_type: str | None = None,
        flash_attn: bool | None = None,
        parallel: int | None = None,
        cpu_threads: int | None = None,
        batch_size: int | None = None,
        ubatch_size: int | None = None,
    ) -> bool:
        """Start a managed llama-server and prove it generates a token.

        KV/FA flags come from the caller's plan (`plan_llama_context`), never
        inferred from `n_gpu_layers`: a CPU-only host handed `n_gpu_layers=-1`
        must not receive GPU KV flags. Omitted KV/FA means llama.cpp's own
        defaults (no flags). `parallel` is emitted as `-np` when set and
        `cpu_threads` as `-t` when set (physical cores from the hardware probe).
        `batch_size`/`ubatch_size` are emitted as `-b`/`-ub` only when set, so
        upstream defaults stand unless the caller configured one.

        The child gets `build_child_env(...)` so the binary directory and its
        runtime library dirs are on the OS loader path (`PATH` on Windows,
        `LD_LIBRARY_PATH` on Linux, `DYLD_LIBRARY_PATH` on macOS).
        """
        self.last_error = None
        try:
            kv = normalize_kv_cache_type(kv_cache_type)
        except ValueError as err:
            self.last_error = str(err)
            return False
        if parallel is not None and (
            isinstance(parallel, bool) or not isinstance(parallel, int) or parallel < 1
        ):
            self.last_error = "parallel must be a positive integer"
            return False
        if cpu_threads is not None and (
            isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1
        ):
            self.last_error = "cpu_threads must be a positive integer"
            return False
        if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
        ):
            self.last_error = "batch_size must be a positive integer"
            return False
        if ubatch_size is not None and (
            isinstance(ubatch_size, bool) or not isinstance(ubatch_size, int) or ubatch_size < 1
        ):
            self.last_error = "ubatch_size must be a positive integer"
            return False
        binary = self.binary
        if not binary:
            self.last_error = (
                "no llama-server binary: install llama.cpp (brew/winget), set "
                "OUTFALL_LLAMACPP_BIN, or run `outfall init` to fetch the pinned build"
            )
            return False
        if self.running():
            await self.stop()
        fa = flash_attn
        port = port or DEFAULT_PORT
        args = [
            binary,
            "-m",
            model_path,
            "--port",
            str(port),
            "--ctx-size",
            str(n_ctx),
            "-ngl",
            str(n_gpu_layers),
        ]
        if kv is not None:
            args += ["-ctk", kv, "-ctv", kv]
        if fa is not None:
            args += ["-fa", "on" if fa else "off"]
        if parallel is not None:
            args += ["-np", str(parallel)]
        if cpu_threads is not None:
            args += ["-t", str(cpu_threads)]
        if batch_size is not None:
            args += ["-b", str(batch_size)]
        if ubatch_size is not None:
            args += ["-ub", str(ubatch_size)]
        log_dir = os.path.dirname(model_path)
        log = os.path.join(log_dir, f"llama-server-{port}.log")
        self.log_path = log
        child_env = build_child_env(binary)
        with open(log, "a", encoding="utf-8") as f:
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *args,
                    stdout=f,
                    stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True,
                    env=child_env,
                )
            except OSError as err:
                self._proc = None
                self.last_error = f"could not execute {binary}: {err}"
                return False
        self._port = port
        healthy = False
        for _ in range(60):
            if self._proc is None or self._proc.returncode is not None:
                code = self._proc.returncode if self._proc else None
                self.last_error = (
                    f"llama-server exited immediately (code {code}) — see {log}."
                    f"{self._log_hint()} "
                    "A binary built for a newer CPU dies here with SIGILL (-4)."
                )
                return False
            try:
                r = await self._http.get(f"http://127.0.0.1:{port}/health", timeout=1)
                if r.status_code == 200:
                    healthy = True
                    break
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        if not healthy:
            self.last_error = (
                f"llama-server did not answer /health on port {port} within 30s"
                f" - see {log}.{self._log_hint()}"
            )
            return False

        # /health is not evidence that the model generates. A server whose
        # weights failed to load, or whose context was rejected, can answer
        # health and then return nothing for every turn — and the router would
        # adopt it as the worker. One token proves the whole path.
        probe = await self.probe_completion(port)
        if probe is not None:
            self.last_error = f"{probe} — see {log}.{self._log_hint()}"
            await self.stop()
            return False
        return True

    def _log_hint(self, lines: int = 8) -> str:
        """Last non-empty log line as a bounded one-line hint for a failure."""
        tail = self.tail_log(lines)
        for raw in reversed(tail):
            last = str(raw).strip()
            if last:
                return f" Last log: {last[:300]}"
        return ""

    async def probe_completion(self, port: int, *, timeout: float = 180.0) -> str | None:
        """Ask the server for one token. Returns an error string, or None if fine.

        Deliberately generous with time: on a CPU-only box the first token can
        take a minute while the model warms, and failing a working server for
        being slow would be worse than not probing at all.
        """
        body = {"prompt": "1", "max_tokens": 1, "temperature": 0.0, "stream": False}
        try:
            r = await self._http.post(
                f"http://127.0.0.1:{port}/v1/completions", json=body, timeout=timeout
            )
        except httpx.HTTPError as err:
            return f"llama-server answered /health but /v1/completions failed: {err}"
        if r.status_code != 200:
            return (
                f"llama-server answered /health but /v1/completions returned "
                f"{r.status_code}: {r.text[:200]}"
            )
        try:
            choices = r.json().get("choices")
        except ValueError:
            return "llama-server returned a non-JSON completion"
        if not isinstance(choices, list) or not choices:
            return "llama-server returned a completion with no choices — the model is not generating"
        return None

    async def stop(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        if proc is None or proc.returncode is not None:
            return
        proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=8)
        except TimeoutError:
            proc.kill()
            await asyncio.wait_for(proc.wait(), timeout=3)

    async def aclose(self) -> None:
        await self.stop()
        if self._owns_http:
            await self._http.aclose()


__all__ = [
    "DEFAULT_PORT",
    "LlamaCppRunner",
    "build_child_env",
    "device_use_from_props",
    "parse_device_use",
    "runtime_library_dirs",
    "system_binary_hints",
]
