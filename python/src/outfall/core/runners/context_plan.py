"""Pure VRAM-aware context planning for the llama.cpp runner.

Measured on the handoff box (2026-12-22, Quadro M4000 8191 MiB, llama.cpp
b11724 CUDA build, Granite-4.2-8B-Q4_K_M: 40 blocks, 32 heads / 8 KV heads,
4096 embedding, ~4.9 GiB file):

* 8192 ctx, q8_0 KV + FA: ~6.1-6.3 GiB used.
* 16384 ctx: 6944 MiB used (model 4876 + context 1360 + compute 123).
* 24576 ctx: 7662 MiB used at load (model 4876 + context 2040 + compute 160);
  real 4k-output requests succeeded; near the practical ceiling of 8 GiB.
* 32768 ctx: exceeds projected free memory (7305 MiB) — OOM.
* With f16 KV the 24576 cache alone would be ~3840 MiB; a default launch at
  24576 with f16 KV can OOM on 8 GiB.

The cache arithmetic matches the measurement exactly: 2 × 40 blocks × 8 KV
heads × 128 head_dim × 34/32 bytes/elem (q8_0 block overhead included) =
87040 bytes/token = 0.0830 MiB/token → 2040 MiB at 24576.

This module is pure except for reading the GGUF header and file size. The
budget is weights ≈ file size × 1.05 + KV(ctx) + ~0.5 GiB compute/overhead
≤ GPU memory. When the requested context does not fit, context is capped down
on a 1024 grid; if even the 2048 minimum does not fit with full offload, the
offloaded layer count is reduced proportionally, and only if that cannot fit
does the plan fall back to CPU with a note. It never returns a GPU plan whose
estimate exceeds the GPU memory.
"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO

GIB = 1024**3

#: GGUF file size → in-memory weights (alignment/duplication margin).
WEIGHT_OVERHEAD_FACTOR = 1.05
#: Compute buffers / CUDA context / allocator headroom kept free on the GPU.
COMPUTE_OVERHEAD_BYTES = int(0.5 * GIB)
#: Chosen contexts are multiples of this.
CTX_GRANULARITY = 1024
#: Below this the worker is not worth launching on the GPU; reduce layers instead.
MIN_GPU_N_CTX = 2048

#: Fallback KV estimate when the GGUF metadata cannot be read: per token for
#: f16, conservative for an 8B-class model (measured Granite-4.2-8B f16 is
#: 160 KiB/token). Scaled by the KV element size for other cache types.
FALLBACK_KV_BYTES_PER_TOKEN_F16 = 256 * 1024

#: Backend-specific KV cache defaults when the caller did not choose one
#: (ADR-014). CUDA q8_0 + flash attention is measured on the handoff box
#: (Granite-4.2-8B on a Quadro M4000: 24k ctx fits 8 GB at 7.66 GiB used);
#: Vulkan gets the same quantised KV default. The remaining GPU backends
#: (Metal, ROCm/HIP, SYCL, OpenVINO, OpenCL/Adreno, Snapdragon) keep the
#: conservative f16 KV default because their q8_0 path is not measured here.
#: CPU gets no KV/FA flags.
BACKEND_KV_DEFAULTS: dict[str, str] = {
    "cuda": "q8_0",
    "vulkan": "q8_0",
    "metal": "f16",
    "rocm": "f16",
    "sycl": "f16",
    "openvino": "f16",
    "opencl": "f16",
    "snapdragon": "f16",
}

#: Backend-specific flash-attention defaults. On for every known GPU backend
#: (ADR-014): `-fa on` is accepted by llama.cpp on all of them and a build
#: whose backend lacks the kernel warns and falls back rather than failing the
#: launch, while the unmeasured backends are already opt-in via the explicit
#: accelerator choice and keep conservative f16 KV. An explicit
#: `flash_attn=` argument always wins.
BACKEND_FLASH_ATTN_DEFAULTS: dict[str, bool | None] = {
    "cuda": True,
    "vulkan": True,
    "metal": True,
    "rocm": True,
    "sycl": True,
    "openvino": True,
    "opencl": True,
    "snapdragon": True,
}

#: Backend names as they appear in the product (hardware probe / accelerator
#: overrides) and upstream asset variants. Case/separator-insensitive input is
#: folded to one of the keys above, or "cpu".
_BACKEND_ALIASES: dict[str, str] = {
    "hip": "rocm",
    "mtl": "metal",
    "adreno": "opencl",
    "hexagon": "snapdragon",
    "qnn": "snapdragon",
    "nvidia": "cuda",
    "apple": "metal",
}
_KNOWN_BACKENDS = frozenset(BACKEND_KV_DEFAULTS) | {"cpu"}
#: Every accepted backend token (canonical names + aliases) → its canonical
#: name. Longest first so `opencl`/`openvino`/`mtl` cannot be shadowed.
_BACKEND_TOKEN_MAP: dict[str, str] = {
    **{name: name for name in _KNOWN_BACKENDS},
    **_BACKEND_ALIASES,
}
_BACKEND_TOKEN_NAMES = tuple(sorted(_BACKEND_TOKEN_MAP, key=len, reverse=True))

#: Bytes per KV element including block overhead (q8_0 is 2-byte scale + 32
#: int8 weights per 32-element block = 34/32; q4_0 is 18/32, etc.).
KV_BYTES_PER_ELEMENT: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34 / 32,
    "q5_1": 24 / 32,
    "q5_0": 22 / 32,
    "q4_1": 20 / 32,
    "q4_0": 18 / 32,
    "iq4_nl": 18 / 32,
}
SUPPORTED_KV_CACHE_TYPES = frozenset(KV_BYTES_PER_ELEMENT)

_GGUF_MAGIC = b"GGUF"
_MAX_METADATA_BYTES = 64 * 1024 * 1024
#: Sanity ceiling for numeric GGUF metadata used in planning arithmetic. A real
#: model is far below this (layers/heads/embedding/context in the thousands);
#: a malicious finite float64 like 1e300 must be rejected before it overflows
#: float arithmetic or produces a nonsense plan.
_MAX_METADATA_INT = 10_000_000
#: Sanity ceiling for wanted-key array materialisation. Wanted keys are scalars
#: or 1-D per-layer numeric arrays (blocks/heads); anything larger or nested is
#: refused rather than materialised.
_MAX_WANTED_ARRAY_ELEMENTS = 4096
#: Sanity ceiling for reported GPU memory in GB (1 PiB).
_MAX_GPU_MEMORY_GB = 1_000_000.0
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("B", 1),  # uint8
    1: ("b", 1),  # int8
    2: ("H", 2),  # uint16
    3: ("h", 2),  # int16
    4: ("I", 4),  # uint32
    5: ("i", 4),  # int32
    6: ("f", 4),  # float32
    7: ("B", 1),  # bool
    10: ("Q", 8),  # uint64
    11: ("q", 8),  # int64
    12: ("d", 8),  # float64
}
_STRING_TYPE = 8
_ARRAY_TYPE = 9
_INVALID = object()
_WANTED_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".block_count", "block_count"),
    (".attention.head_count_kv", "head_count_kv"),
    (".attention.head_count", "head_count"),
    (".embedding_length", "embedding_length"),
    (".context_length", "context_length"),
)


@dataclass(frozen=True)
class ContextPlan:
    """What the llama.cpp runner should be launched with."""

    n_ctx: int
    n_gpu_layers: int
    kv_cache_type: str | None
    flash_attn: bool | None
    #: Present when the planner reduced context/layers or fell back to CPU.
    note: str | None = None
    kv_bytes_per_token: int = 0
    estimated_vram_bytes: int = 0
    block_count: int = 0


def normalize_kv_cache_type(value: str | None) -> str | None:
    """Validate and lowercase a KV cache type; None/blank means engine default."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("kvCacheType must be a string")
    cleaned = value.strip().lower()
    if not cleaned:
        return None
    if cleaned not in SUPPORTED_KV_CACHE_TYPES:
        allowed = ", ".join(sorted(SUPPORTED_KV_CACHE_TYPES))
        raise ValueError(f"unsupported kvCacheType {value!r}; expected one of {allowed}")
    return cleaned


def normalize_backend(value: str | None) -> str | None:
    """Fold a backend/accelerator label to its canonical backend name.

    Accepts asset variants and common aliases: ``hip`` → ``rocm``, ``cuda-13``
    / ``cuda-12`` / ``cuda-12.8`` → ``cuda``, ``sycl-fp16`` → ``sycl``,
    ``rocm-10.0`` → ``rocm``, ``openvino-2026.5.1`` → ``openvino``,
    ``opencl-adreno`` → ``opencl``. ``None``/blank → ``None``. An unrecognised
    explicit string is returned normalised (lowercased, trimmed) so the planner
    can apply its conservative unknown-backend policy rather than silently
    treating it as the measured CUDA default.
    """
    if value is None or not isinstance(value, str):
        return None
    cleaned = value.strip().lower().replace("_", "-")
    if not cleaned:
        return None
    # Asset variants carry a version/flavour tail: `cuda-13.5`, `sycl-fp32`,
    # `openvino-2026.5.1`, `opencl-adreno`, `cuda.13-5`, `rocm/hip-10`. Cut at
    # the EARLIEST separator of any kind so a mixed `name.13-5` / `name/alias-10`
    # folds to the leading backend token, not to a slice up to the first
    # separator kind found.
    cut = len(cleaned)
    for sep in ("/", "-", ".", " ", ":"):
        index = cleaned.find(sep)
        if index != -1:
            cut = min(cut, index)
    cleaned = cleaned[:cut]
    if not cleaned:
        return None
    # Exact alias/canonical and digit-suffixed forms without a separator
    # (`cuda13`, `mtl0`, `metal0`, `hip0`, `sycl0`, `vulkan0`, `openvino0`,
    # `opencl0`, `adreno0`, `hexagon0`). A non-digit suffix is left untouched
    # so an unknown token stays conservative rather than guessing a backend.
    for token in _BACKEND_TOKEN_NAMES:
        if not cleaned.startswith(token):
            continue
        suffix = cleaned[len(token) :]
        if not suffix or suffix.isdigit():
            return _BACKEND_TOKEN_MAP[token]
    return cleaned


# ---------------------------------------------------------------------------
# Minimal GGUF metadata reader (header + KV pairs only)
# ---------------------------------------------------------------------------


class _Truncated(Exception):
    """Malformed or truncated GGUF metadata."""


def _read_exact(f: BinaryIO, n: int, budget: list[int]) -> bytes:
    if n < 0 or n > budget[0]:
        raise _Truncated()
    data = f.read(n)
    if len(data) != n:
        raise _Truncated()
    budget[0] -= n
    return data


def _read_string(f: BinaryIO, budget: list[int]) -> str:
    (n,) = struct.unpack("<Q", _read_exact(f, 8, budget))
    return _read_exact(f, n, budget).decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, vtype: int, budget: list[int], depth: int = 0) -> Any:
    scalar = _SCALAR_FORMATS.get(vtype)
    if scalar is not None:
        fmt, size = scalar
        value = struct.unpack("<" + fmt, _read_exact(f, size, budget))[0]
        if fmt in ("f", "d") and not math.isfinite(value):
            # inf/nan in metadata would overflow later arithmetic; consume the
            # value but treat it as absent so parsing continues safely.
            return _INVALID
        return value
    if vtype == _STRING_TYPE:
        return _read_string(f, budget)
    if vtype == _ARRAY_TYPE:
        # Wanted keys only carry scalars or a 1-D array (e.g. per-layer KV
        # heads). Refuse nested arrays and oversized counts before allocating,
        # so a pathological GGUF cannot blow memory or block the reader loop.
        if depth >= 1:
            raise _Truncated()
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4, budget))
        (count,) = struct.unpack("<Q", _read_exact(f, 8, budget))
        if count > _MAX_WANTED_ARRAY_ELEMENTS:
            raise _Truncated()
        if elem_type == _ARRAY_TYPE:
            raise _Truncated()
        return [_read_value(f, elem_type, budget, depth + 1) for _ in range(count)]
    raise _Truncated()


def _seek_forward(f: BinaryIO, size: int, budget: list[int]) -> None:
    """Advance `size` bytes, refusing negative or over-budget jumps."""
    if size < 0 or size > budget[0]:
        raise _Truncated()
    f.seek(size, os.SEEK_CUR)
    budget[0] -= size


def _skip_value(f: BinaryIO, vtype: int, budget: list[int], depth: int = 0) -> None:
    scalar = _SCALAR_FORMATS.get(vtype)
    if scalar is not None:
        _read_exact(f, scalar[1], budget)
        return
    if vtype == _STRING_TYPE:
        (n,) = struct.unpack("<Q", _read_exact(f, 8, budget))
        _seek_forward(f, n, budget)
        return
    if vtype == _ARRAY_TYPE:
        if depth >= 3:
            raise _Truncated()
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4, budget))
        (count,) = struct.unpack("<Q", _read_exact(f, 8, budget))
        if count <= 1024:
            for _ in range(count):
                _skip_value(f, elem_type, budget, depth + 1)
            return
        # Large arrays (tokenizer vocabulary etc.): skip without materialising.
        # Fixed-width scalars can be seeked in one step; string arrays (the
        # `tokenizer.ggml.tokens` case — tens of thousands of strings) are
        # walked as 8-byte length + seek per element, bounded by the budget.
        scalar = _SCALAR_FORMATS.get(elem_type)
        if scalar is not None:
            _seek_forward(f, scalar[1] * count, budget)
            return
        if elem_type == _STRING_TYPE:
            if count > budget[0] // 8:
                raise _Truncated()
            for _ in range(count):
                (n,) = struct.unpack("<Q", _read_exact(f, 8, budget))
                _seek_forward(f, n, budget)
            return
        if elem_type == _ARRAY_TYPE:
            for _ in range(count):
                _skip_value(f, elem_type, budget, depth + 1)
            return
        raise _Truncated()
    raise _Truncated()


def read_gguf_metadata(path: str) -> dict[str, Any]:
    """Read architecture KV metadata from a GGUF file; `{}` on any failure.

    Returns normalized keys: ``architecture``, ``block_count``,
    ``head_count``, ``head_count_kv`` (int or per-layer list),
    ``embedding_length``, ``context_length``. Never raises on a malformed,
    truncated, or missing file — the planner falls back to constants. Keys
    already parsed are kept when a later value is malformed or unsupported.
    """
    if not path:
        return {}
    budget = [_MAX_METADATA_BYTES]
    found: dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if _read_exact(f, 4, budget) != _GGUF_MAGIC:
                return {}
            (version,) = struct.unpack("<I", _read_exact(f, 4, budget))
            if version < 1 or version > 3:
                return {}
            _read_exact(f, 8, budget)  # tensor_count
            (kv_count,) = struct.unpack("<Q", _read_exact(f, 8, budget))
            if kv_count > 1_000_000:
                return {}
            for _ in range(kv_count):
                try:
                    key = _read_string(f, budget)
                    (vtype,) = struct.unpack("<I", _read_exact(f, 4, budget))
                    normalized: str | None
                    if key == "general.architecture":
                        normalized = "architecture"
                    else:
                        normalized = next(
                            (name for suffix, name in _WANTED_SUFFIXES if key.endswith(suffix)),
                            None,
                        )
                    if normalized is None:
                        _skip_value(f, vtype, budget)
                        continue
                    value = _read_value(f, vtype, budget)
                    if value is not _INVALID:
                        found.setdefault(normalized, value)
                except (_Truncated, struct.error, ValueError, OverflowError, RecursionError):
                    # Keep what was already parsed; the stream position is no
                    # longer trustworthy, so stop reading here.
                    break
    except (OSError, _Truncated, struct.error, ValueError, OverflowError, RecursionError):
        return found
    return found


def _bounded_positive_int(value: Any) -> int:
    """A positive int within the sane metadata range, else 0.

    Handles huge finite float64 metadata (e.g. 1e300) and huge ints without
    letting `math.isfinite` or later float arithmetic raise OverflowError.
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value if 0 < value <= _MAX_METADATA_INT else 0
    if isinstance(value, float):
        try:
            if not math.isfinite(value) or value <= 0 or value > _MAX_METADATA_INT:
                return 0
            return int(value)
        except (OverflowError, ValueError):
            return 0
    return 0


def _as_positive_int(value: Any) -> int:
    if isinstance(value, list):
        numbers = [_bounded_positive_int(v) for v in value[:_MAX_WANTED_ARRAY_ELEMENTS]]
        return max(numbers, default=0)
    return _bounded_positive_int(value)


def _finite_gb(value: Any) -> float:
    """A finite, non-negative GB figure; inf/nan/negative/junk → 0 (unknown)."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(number) or number < 0 or number > _MAX_GPU_MEMORY_GB:
        return 0.0
    return number


def kv_bytes_per_token(metadata: dict[str, Any] | None, kv_type: str) -> int:
    """KV cache bytes consumed per token for `kv_type`, from GGUF metadata.

    `2 × blocks × head_count_kv × head_dim × bytes_per_elem`, with
    `head_dim = embedding_length / head_count`. Falls back to a conservative
    per-token constant when the metadata is missing or incomplete.
    """
    type_key = kv_type if kv_type in KV_BYTES_PER_ELEMENT else "f16"
    bytes_per_elem = KV_BYTES_PER_ELEMENT[type_key]
    meta = metadata or {}
    blocks = _as_positive_int(meta.get("block_count"))
    embedding = _as_positive_int(meta.get("embedding_length"))
    heads = _as_positive_int(meta.get("head_count"))
    raw_kv = meta.get("head_count_kv")
    total_kv_heads = 0
    if isinstance(raw_kv, list):
        for v in raw_kv[:_MAX_WANTED_ARRAY_ELEMENTS]:
            bounded = _bounded_positive_int(v)
            if bounded:
                total_kv_heads += bounded
    else:
        kv_heads = _as_positive_int(raw_kv)
        if blocks and kv_heads:
            total_kv_heads = blocks * kv_heads
    if blocks and embedding and heads and total_kv_heads:
        try:
            head_dim = embedding / heads
            elems = 2.0 * total_kv_heads * head_dim
            if elems > 0 and math.isfinite(elems):
                return max(1, math.ceil(elems * bytes_per_elem))
        except (OverflowError, ValueError):
            pass
    return max(1, math.ceil(FALLBACK_KV_BYTES_PER_TOKEN_F16 * bytes_per_elem / 2.0))


def _estimate_vram(
    fraction: float, ctx: int, kv_per_token: int, weights_bytes: int
) -> int:
    weights = math.ceil(weights_bytes * fraction)
    kv = math.ceil(ctx * kv_per_token * fraction)
    return COMPUTE_OVERHEAD_BYTES + weights + kv


def plan_llama_context(
    model_path: str,
    requested_ctx: int,
    n_gpu_layers: int,
    *,
    gpu: bool = False,
    gpu_memory_gb: float = 0.0,
    gpu_free_memory_gb: float = 0.0,
    backend: str | None = None,
    kv_cache_type: str | None = None,
    flash_attn: bool | None = None,
    model_size_bytes: int | None = None,
) -> ContextPlan:
    """Plan a llama.cpp launch; never raises on hostile model metadata.

    An invalid explicit `kv_cache_type` is a caller error and still raises
    ValueError (the manager refuses it). Numeric/metadata failures fall back to
    the requested context/layers with a note instead of raising OverflowError
    out of an async handler.
    """
    explicit_kv = normalize_kv_cache_type(kv_cache_type)
    try:
        requested_ctx_int = int(requested_ctx)
    except (TypeError, ValueError, OverflowError):
        requested_ctx_int = 8192
    if requested_ctx_int < 1:
        requested_ctx_int = 1
    try:
        requested_layers = int(n_gpu_layers)
    except (TypeError, ValueError, OverflowError):
        requested_layers = -1
    try:
        return _plan_llama_context(
            model_path,
            requested_ctx_int,
            requested_layers,
            gpu=gpu,
            gpu_memory_gb=gpu_memory_gb,
            gpu_free_memory_gb=gpu_free_memory_gb,
            backend=backend,
            kv_cache_type=kv_cache_type,
            flash_attn=flash_attn,
            model_size_bytes=model_size_bytes,
        )
    except (OverflowError, ValueError):
        return ContextPlan(
            n_ctx=requested_ctx_int,
            n_gpu_layers=requested_layers,
            kv_cache_type=explicit_kv,
            flash_attn=flash_attn,
            note=(
                "model metadata could not be planned safely — "
                "keeping the requested context/layers"
            ),
        )


def _plan_llama_context(
    model_path: str,
    requested_ctx: int,
    n_gpu_layers: int,
    *,
    gpu: bool = False,
    gpu_memory_gb: float = 0.0,
    gpu_free_memory_gb: float = 0.0,
    backend: str | None = None,
    kv_cache_type: str | None = None,
    flash_attn: bool | None = None,
    model_size_bytes: int | None = None,
) -> ContextPlan:
    """Plan a llama.cpp launch that fits the GPU's measured VRAM.

    CPU-only (`gpu=False`, `n_gpu_layers == 0` or `backend == "cpu"`) and a GPU
    whose memory is unknown keep the requested context and layers unchanged and
    only carry explicit KV/FA flags. On a GPU with known memory: free VRAM is
    used when known (`gpu_free_memory_gb`), falling back to total memory (whose
    estimate already keeps the 0.5 GiB compute reserve); KV/FA defaults follow
    the normalised backend (CUDA/Vulkan → q8_0 + flash attention, the other
    known GPU backends → conservative f16 + flash attention, unknown explicit
    backend → f16 with no FA flag, explicit overrides win); the context is capped on a 1024 grid,
    then GPU offload is reduced proportionally if the minimum context cannot
    fit, and only then does it fall back to CPU with a note.
    """
    try:
        requested_ctx_int = int(requested_ctx)
    except (TypeError, ValueError, OverflowError):
        requested_ctx_int = 8192
    if requested_ctx_int < 1:
        requested_ctx_int = 1
    try:
        requested_layers = int(n_gpu_layers)
    except (TypeError, ValueError, OverflowError):
        requested_layers = -1
    explicit_kv = normalize_kv_cache_type(kv_cache_type)
    backend_name = normalize_backend(backend)
    total_gb = _finite_gb(gpu_memory_gb)
    free_gb = _finite_gb(gpu_free_memory_gb)

    # CPU-only: keep the requested context/layers; only explicit KV/FA flags.
    if not gpu or requested_layers == 0 or backend_name == "cpu":
        return ContextPlan(
            n_ctx=requested_ctx_int,
            n_gpu_layers=requested_layers,
            kv_cache_type=explicit_kv,
            flash_attn=flash_attn,
        )

    # GPU offload defaults follow the backend (ADR-014):
    # * no backend named → the legacy NVIDIA-class default, measured CUDA
    #   q8_0 KV + flash attention;
    # * a known GPU backend → its table entry (cuda/vulkan q8_0; metal/rocm/
    #   sycl/openvino/opencl/snapdragon conservative f16) with flash attention
    #   on per ADR-014;
    # * an unknown explicit backend → conservative f16 KV and no flash-attn
    #   flag (left to upstream) rather than assuming the measured CUDA path.
    if backend_name is None:
        default_kv: str = "q8_0"
        default_fa: bool | None = True
    elif backend_name in BACKEND_KV_DEFAULTS:
        default_kv = BACKEND_KV_DEFAULTS[backend_name]
        default_fa = BACKEND_FLASH_ATTN_DEFAULTS.get(backend_name)
    else:
        default_kv = "f16"
        default_fa = None
    resolved_kv = explicit_kv or default_kv
    resolved_fa = default_fa if flash_attn is None else bool(flash_attn)

    # Free memory is the real budget when known (it already excludes desktop /
    # other apps); total is the fallback when only total was reported.
    using_free = free_gb > 0.0
    effective_gb = free_gb if using_free else total_gb
    memory_label = (
        f"{free_gb:g} GB free VRAM" if using_free else f"{total_gb:g} GB VRAM"
    )

    # No memory number: leave the requested context/layers untouched.
    if effective_gb <= 0.0:
        return ContextPlan(
            n_ctx=requested_ctx_int,
            n_gpu_layers=requested_layers,
            kv_cache_type=resolved_kv,
            flash_attn=resolved_fa,
        )

    metadata = read_gguf_metadata(model_path) if model_path else {}
    size = model_size_bytes if model_size_bytes and model_size_bytes > 0 else None
    if size is None and model_path:
        try:
            size = os.path.getsize(model_path)
        except OSError:
            size = None
    if size is None or size <= 0:
        return ContextPlan(
            n_ctx=requested_ctx_int,
            n_gpu_layers=requested_layers,
            kv_cache_type=resolved_kv,
            flash_attn=resolved_fa,
            note="model size unknown — context was not planned against GPU memory",
        )

    notes: list[str] = []
    target_ctx = requested_ctx_int
    trained_ctx = _as_positive_int(metadata.get("context_length"))
    if trained_ctx and target_ctx > trained_ctx:
        target_ctx = max(1, (trained_ctx // CTX_GRANULARITY) * CTX_GRANULARITY or trained_ctx)
        notes.append(f"context capped to the model's trained context ({target_ctx})")

    available = int(effective_gb * GIB)
    weights_bytes = int(size * WEIGHT_OVERHEAD_FACTOR)
    kv_per_token = kv_bytes_per_token(metadata, resolved_kv)
    blocks = _as_positive_int(metadata.get("block_count"))
    min_ctx = min(target_ctx, MIN_GPU_N_CTX)

    fraction = (
        1.0
        if requested_layers < 0 or blocks <= 0 or requested_layers >= blocks
        else requested_layers / blocks
    )

    estimate = _estimate_vram(fraction, target_ctx, kv_per_token, weights_bytes)
    if estimate <= available:
        note = "; ".join(notes) if notes else None
        return ContextPlan(
            n_ctx=target_ctx,
            n_gpu_layers=requested_layers,
            kv_cache_type=resolved_kv,
            flash_attn=resolved_fa,
            note=note,
            kv_bytes_per_token=kv_per_token,
            estimated_vram_bytes=estimate,
            block_count=blocks,
        )

    # Requested context does not fit at the requested offload: cap context.
    kv_fraction = max(1, math.ceil(kv_per_token * fraction))
    headroom = available - COMPUTE_OVERHEAD_BYTES - math.ceil(weights_bytes * fraction)
    capped = (headroom // kv_fraction // CTX_GRANULARITY) * CTX_GRANULARITY if headroom > 0 else 0
    if capped >= min_ctx:
        chosen_ctx = min(target_ctx, capped)
        new_layers = requested_layers
        chosen_fraction = fraction
        notes.append(
            f"context capped from {target_ctx} to {chosen_ctx} to fit {memory_label} "
            f"({resolved_kv} KV)"
        )
    else:
        # Even the minimum context does not fit at this offload: reduce layers.
        if blocks > 0:
            denominator = weights_bytes + min_ctx * kv_per_token
            max_fraction = (available - COMPUTE_OVERHEAD_BYTES) / denominator if denominator > 0 else 0.0
            new_layers = min(blocks, int(math.floor(max_fraction * blocks)))
            if requested_layers > 0:
                new_layers = min(new_layers, requested_layers)
            # Rounding/ceil can push the estimate over; step down until safe.
            while new_layers > 0 and _estimate_vram(
                new_layers / blocks, min_ctx, kv_per_token, weights_bytes
            ) > available:
                new_layers -= 1
        else:
            new_layers = 0

        if new_layers > 0 and blocks > 0:
            chosen_fraction = new_layers / blocks
            kv_frac = max(1, math.ceil(kv_per_token * chosen_fraction))
            rem = available - COMPUTE_OVERHEAD_BYTES - math.ceil(weights_bytes * chosen_fraction)
            max_at_layers = (rem // kv_frac // CTX_GRANULARITY) * CTX_GRANULARITY if rem > 0 else 0
            chosen_ctx = max(min_ctx, min(target_ctx, max_at_layers))
            while chosen_ctx > min_ctx and _estimate_vram(
                chosen_fraction, chosen_ctx, kv_per_token, weights_bytes
            ) > available:
                chosen_ctx -= CTX_GRANULARITY
            notes.append(
                f"GPU offload reduced from "
                f"{requested_layers if requested_layers >= 0 else 'all'} "
                f"to {new_layers} of {blocks} layers to fit {memory_label}"
            )
            if chosen_ctx < target_ctx:
                notes.append(f"context capped from {target_ctx} to {chosen_ctx}")
        else:
            # Cannot fit even the minimum context on the GPU: run on CPU.
            return ContextPlan(
                n_ctx=target_ctx,
                n_gpu_layers=0,
                kv_cache_type=None,
                flash_attn=None,
                note=(
                    f"model does not fit in {memory_label} even at {min_ctx} ctx — "
                    "falling back to CPU"
                    + (f" ({'; '.join(notes)})" if notes else "")
                ),
                kv_bytes_per_token=kv_per_token,
                estimated_vram_bytes=0,
                block_count=blocks,
            )

    final_estimate = _estimate_vram(chosen_fraction, chosen_ctx, kv_per_token, weights_bytes)
    # Defensive: the arithmetic above already enforces this; never return an
    # over-budget GPU plan.
    if final_estimate > available:
        return ContextPlan(
            n_ctx=target_ctx,
            n_gpu_layers=0,
            kv_cache_type=None,
            flash_attn=None,
            note=f"plan exceeded {memory_label} — falling back to CPU",
            kv_bytes_per_token=kv_per_token,
            estimated_vram_bytes=0,
            block_count=blocks,
        )
    return ContextPlan(
        n_ctx=chosen_ctx,
        n_gpu_layers=new_layers,
        kv_cache_type=resolved_kv,
        flash_attn=resolved_fa,
        note="; ".join(notes) if notes else None,
        kv_bytes_per_token=kv_per_token,
        estimated_vram_bytes=final_estimate,
        block_count=blocks,
    )


__all__ = [
    "BACKEND_FLASH_ATTN_DEFAULTS",
    "BACKEND_KV_DEFAULTS",
    "COMPUTE_OVERHEAD_BYTES",
    "CTX_GRANULARITY",
    "FALLBACK_KV_BYTES_PER_TOKEN_F16",
    "KV_BYTES_PER_ELEMENT",
    "MIN_GPU_N_CTX",
    "SUPPORTED_KV_CACHE_TYPES",
    "WEIGHT_OVERHEAD_FACTOR",
    "ContextPlan",
    "kv_bytes_per_token",
    "normalize_backend",
    "normalize_kv_cache_type",
    "plan_llama_context",
    "read_gguf_metadata",
]
