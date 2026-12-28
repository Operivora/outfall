# Local Model Command Center — model runners

The dashboard is a control plane for the machine's local models, not a status
page.

> **Two managed worker engines, in order: vLLM first, llama.cpp second.**
> **Deployment rule: vLLM is for servers / cloud GPU boxes; llama.cpp is for
> laptops / local machines.**
>
> 1. **vLLM** — server / cloud GPU worker engine. It speaks the
>    OpenAI-compatible chat endpoint and returns native tool calls, so its
>    worker config is `local.provider: "openai"` (ADR-001;
>    `core/runners/vllm.py`).
> 2. **llama.cpp** — laptop / local worker engine. `llama-server` is managed
>    with `local.provider: "completions"`: Outfall renders and parses the
>    worker protocol itself (`WORKER-CONTRACT.md` §3; `core/runners/llamacpp.py`).
>    When the model's own chat template advertises tool support through
>    `GET /props` (`chat_template_caps.supports_tools` and `supports_tool_calls`),
>    tool turns are sent to `/v1/chat/completions` so the model uses the tool
>    format it was trained on. Hosts without a tool-capable template keep the
>    completion protocol. No per-model configuration is required either way.
>    Runtime acquisition is vendor-aware (ADR-014): pinned build **b13710**
>    selects the matching asset for the OS/arch, vendor and driver (CUDA 12/13,
>    Vulkan, Metal, ROCm, SYCL, OpenVINO, OpenCL/Adreno, Snapdragon, CPU) and
>    launch passes GPU offload automatically. A cached CPU-only runtime on a GPU
>    host is kept only as a fallback while an accelerated build is fetched and
>    proved; `accelerator: "cpu"` and the other explicit `--accelerator` choices
>    remain overrides. Unmeasured backends never become silent defaults.
>
> Ollama stays a zero-install compatibility host for `outfall init` (also
> `provider: "openai"`); it is not a managed runner. Every launch path in
> `core/runners/` is checked by `tests/worker_host_conformance_test.py` to
> write only the sanctioned providers (`openai` or `completions`).

The runners still converge on the same thing — a local OpenAI-compatible
endpoint — so the router's worker stack and the ASK/privacy/delegation pipeline
never change: the panel just points `config.local` at the live server.

## Runners

| runner     | role                   | detection                                                | managed process            |
|------------|------------------------|----------------------------------------------------------|----------------------------|
| `vllm`     | server / cloud GPU engine (1st) | `vllm` binary (PATH or `OUTFALL_VLLM_BIN`)        | `vllm serve` subprocess    |
| `llama.cpp`| laptop / local engine (2nd) | `llama-server` binary (PATH or env) · models dir scan | `llama-server` subprocess  |
| `unsloth`  | GGUF builder (not a server) | `import unsloth` probe via `python3` (env override)  | conversion subprocess      |
| `codespace`| the same llama.cpp, hosted elsewhere | authenticated `gh` CLI (`gh auth status`) | codespace + `gh cs ports forward` |

### Environment

| var                          | default                          |
|------------------------------|----------------------------------|
| `OUTFALL_MODELS_DIR`    | `~/.outfall/models`         |
| `OUTFALL_VLLM_BIN`      | `vllm` via PATH                  |
| `OUTFALL_VLLM_LOG_DIR`  | `~/.outfall/logs`                |
| `OUTFALL_LLAMACPP_BIN`  | `llama-server` via PATH          |
| `OUTFALL_UNSLOTH_PYTHON`| `python3`                        |
| `OUTFALL_GH_BIN`        | `gh` via PATH                    |
| `OUTFALL_CODESPACE_NAME`| `outfall-worker` (display name)  |
| `OUTFALL_CODESPACE_HOME`| `$HOME` inside the codespace     |

## Hardware detection and auto-optimisation (ADR-014)

`core/runners/hardware.py` probes the machine for the local engine and reports
the result in `/api/status` and `/api/runners` (`hardware`). The probe is
vendor-aware and bounded:

- **NVIDIA / CUDA** — `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap`
  (also the standard Windows NVSMI paths), parsed from the right: with the
  5-column query the last field is `compute_cap`, the previous one is the
  driver, the previous two are memory, and the rest is the name. A 4-column
  line (no `compute_cap`) takes the last field as the driver, and the older
  3-column and 2-column forms stay accepted. `compute_cap` is recorded on the
  probe and exposed as `cudaComputeCap` (e.g. `"5.2"`); it is absent when the
  driver does not report it. With no `nvidia-smi`, `/dev/nvidia0` alone still reports
  vendor `nvidia` with `cuda_major = 12` and an unknown driver; a host-side
  `/proc/driver/nvidia/version` entry without the device node is not enough.
  `cuda_major` rule: driver major **≥ 580 → 13**, **≥ 525 or unknown → 12**,
  older → **0** (the backend then falls to Vulkan). Backend `cuda`; total **and
  free** VRAM are recorded.
- **Apple Silicon** — `darwin/arm64` reports `metal` with unified memory.
- **AMD / Intel / Qualcomm (Vulkan)** — `vulkaninfo --summary`, Linux
  `/sys/class/drm/card*/device`, or Windows WMI `Win32_VideoController`
  classify the vendor (`nvidia`, `amd`, `intel`, `qualcomm`, `apple`); PCI ids
  `0x1002`/AMD → `amd`, `0x8086`/Intel → `intel`, `0x10de`/NVIDIA → `nvidia`,
  Adreno/Qualcomm → `qualcomm`. Default `gpu_backend` stays the safe measured
  path: `nvidia` + `cuda_major > 0` → `cuda`; `apple` → `metal`; `amd`/`intel`
  → `vulkan`; `qualcomm` arm64 → `vulkan`. `gpu_driver` is the NVIDIA driver
  version or the WMI driver version where available.
- **CPU** — model name, physical + logical cores and SIMD tier where knowable:
  macOS (`sysctl hw.physicalcpu hw.logicalcpu machdep.cpu.brand_string`),
  Windows (`Win32_Processor` via bounded PowerShell CIM and
  `IsProcessorFeaturePresent`), Linux `/proc/cpuinfo`.
- **Available accelerators** — `accelerators` is the ordered tuple of explicit
  choices this machine can use, e.g. `("cuda", "vulkan", "cpu")`:
  NVIDIA (`cuda_major > 0`) → `cuda, vulkan, cpu` (else `vulkan, cpu`);
  AMD → `vulkan, rocm, cpu` on Windows x64 else `vulkan, cpu`;
  Intel x64 → `vulkan, sycl, openvino, cpu`; Qualcomm →
  Windows arm64 `vulkan, opencl, cpu` and Linux arm64
  `vulkan, snapdragon, cpu`; Apple arm64 → `metal, cpu`; CPU-only → `cpu`.
  ROCm/SYCL/OpenVINO/OpenCL/Snapdragon are **opt-in** via `--accelerator`,
  never silent defaults.

`HardwareProbe.to_dict()` carries `gpuBackend`, `gpuFreeMemoryGb`, `gpuCount`,
`vulkan`, `metal`, `simd`, `cpuModel`, `physicalCores`, `gpuVendor`, `gpuDriver`,
`cudaMajor`, `cudaComputeCap` and `accelerators` beside the original
`gpu`/`gpuName`/`gpuMemoryGb`/`cpuCores`/`cudaAvailable`/`memGb` fields.

### Pinned build and OS × hardware asset matrix

`core/runners/llama_release.py` pins **`PINNED_BUILD = "b13710"`** (override
with `--build` / config `build`). Upstream `ggml-org/llama.cpp` `v1.2.0`
publishes only `nightly-tag.txt`; the binaries live on nightly tags, latest
**b13710**. The tests embed the real b13710 asset-name fixture so pattern drift
fails hermetically. Assets are selected by OS/arch and backend, with explicit
override aliases and a `variant` identity on `AssetChoice`
(e.g. `cuda-13.5`, `cuda-12.8`, `cuda-12.4`, `rocm-10.0`, `sycl-fp16`,
`sycl-fp32`, `openvino-2026.5.1`, `opencl-adreno`, `s390x`); `accelerator`
stays normalised (`cuda|vulkan|metal|rocm|sycl|openvino|opencl|snapdragon|cpu`).

| OS / arch | Automatic order (by backend) | Explicit `--accelerator` overrides | Variant examples |
|---|---|---|---|
| linux x64 | `cuda` (13.5 if `cuda_major >= 13` else 12.8) → `vulkan` → `cpu` | `cuda`, `cuda-13`, `cuda-13.5`, `cuda-12`, `cuda-12.8`, `sycl`, `sycl-fp16`, `sycl-fp32`, `openvino`, `vulkan`, `cpu` | `cuda-13.5`, `cuda-12.8`, `sycl-fp16`, `sycl-fp32`, `openvino-2026.5.1` |
| linux arm64 | `cuda-13.5` → `vulkan` → `cpu` | `cuda`, `cuda-13`, `cuda-13.5`, `vulkan`, `snapdragon`, `cpu` | `cuda-13.5`, `snapdragon` |
| linux s390x | `cpu` (`ubuntu-26.04-s390x` preferred, then `ubuntu-s390x`) | `cpu` | `s390x` |
| windows x64 | `cuda` (13.5 if `cuda_major >= 13` else 12.4) → `vulkan` → `cpu`; `amd`/`intel` → `vulkan` | `cuda`, `cuda-13`, `cuda-13.5`, `cuda-12`, `cuda-12.4`, `rocm`, `hip`, `rocm-10.0`, `sycl`, `openvino`, `vulkan`, `cpu` | `cuda-13.5`, `cuda-12.4`, `rocm-10.0`, `sycl`, `openvino-2026.5.1` |
| windows arm64 | `cuda-13.5` (nvidia) → `vulkan` → `cpu`; `qualcomm` → `vulkan` | `cuda`, `cuda-13`, `cuda-13.5`, `vulkan`, `opencl`, `adreno`, `opencl-adreno`, `cpu` | `cuda-13.5`, `opencl-adreno` |
| macos arm64 | `metal` (only asset; `cpu` mode uses the same build with an honest note) | `metal`, `cpu` | `metal` |
| macos x64 | none upstream (`unsupported_reason`: build from source / `OUTFALL_LLAMACPP_BIN`) | — | — |

Upstream b13710 assets this matrix resolves include Linux x64
`ubuntu-x64`, `ubuntu-cuda-12.8-x64`, `ubuntu-cuda-13.5-x64`, `ubuntu-vulkan-x64`,
`ubuntu-sycl-fp16-x64`, `ubuntu-sycl-fp32-x64`, `ubuntu-openvino-2026.5.1-x64`
and s390x builds; Linux arm64 `ubuntu-arm64`, `ubuntu-vulkan-arm64`,
`ubuntu-cuda-13.5-arm64`, `linux-arm64-snapdragon`; Windows x64 `win-cpu-x64`,
`win-cuda-12.4-x64`, `win-cuda-13.5-x64`, `win-vulkan-x64`, `win-rocm-10.0-x64`,
`win-sycl-x64`, `win-openvino-2026.5.1-x64`; Windows arm64 `win-cpu-arm64`,
`win-cuda-13.5-arm64`, `win-vulkan-arm64`, `win-opencl-adreno-arm64`; macOS
`macos-arm64` only. CPU assets are anchored so they never match an accelerated
name, and `cudart-llama-…` companions are never picked as the build.

**CUDA companion runtimes.** The build links `libcudart`/`libcublas` and does
not contain them; upstream publishes `cudart-llama-…` companions for CUDA
12.8/13.5 Linux and 12.4/13.5 Windows x64/arm64. They are matched by the shared
`bin-…` tail of the build name, unpacked beside the binary (not in a sibling),
and the launch environment puts the runtime tree on the loader path.

**Selection and fallback rules.**

- Automatic selection starts from the default backend and may fall back
  `cuda → vulkan → cpu` when an asset is missing or the device proof fails;
  a cached CPU runtime on a GPU host is upgraded when an accelerated build can
  be proved.
- **CUDA 13 requires compute capability ≥ 7.5.** CUDA 13 dropped support for
  older GPUs (Maxwell/Pascal and below); an NVIDIA driver `≥ 580` (so
  `cuda_major == 13`) is not sufficient on its own. The selector uses the
  probed compute capability: when it is below 7.5 it picks the **CUDA 12**
  tier even though the driver reports CUDA major 13. Measured on a Quadro
  M4000 (CC 5.2, driver 582.99): the pinned b13710 CUDA 13 build crashes at
  model load (`ggml-cuda.cu:115: CUDA error`), while b11724 CUDA 12 works.
  An explicit `--accelerator cuda-13` / `cuda-13.5` remains a **strict
  override** — the requested tier is attempted and the accelerator proof
  refuses it rather than silently substituting another build.
- An explicit GPU accelerator stays strict — a requested CUDA/ROCm/SYCL/…
  build that cannot be proved does not silently become a CPU launch. The one
  honest exception is explicit `accelerator="cpu"` on macOS arm64: upstream
  ships only the Metal-compiled build, so it is acquired and used in CPU mode,
  labelled `accelerator: "metal"`, `requestedAccelerator: "cpu"` with a note.
- Explicit `accelerator="cpu"` never selects a CUDA/Vulkan build. ROCm, SYCL,
  OpenVINO, OpenCL and Snapdragon are explicit-only.
- `outfall init --accelerator` and `POST /api/runtime/acquire` accept the
  full resolver list (`llama_release.SUPPORTED_ACCELERATORS`):
  `cuda`, `cuda-13`, `cuda-13.5`, `cuda-12`, `cuda-12.8`, `cuda-12.4`,
  `sycl`, `sycl-fp16`, `sycl-fp32`, `openvino`, `rocm`, `hip`, `rocm-10.0`,
  `opencl`, `adreno`, `opencl-adreno`, `snapdragon`, `vulkan`, `metal`, `cpu`.
  Unknown values are refused (CLI exits with the allowed list; API answers
  400).

### Backend launch customisation

`plan_llama_context` chooses KV cache and flash-attention defaults per backend:

| backend | KV cache | flash attention |
|---|---|---|
| `cuda` | `q8_0` | on (the measured path) |
| `vulkan` | `q8_0` | on |
| `metal` | `f16` | on (safe default) |
| `rocm`, `sycl`, `openvino`, `opencl`, `snapdragon` | `f16` (conservative, overridable via `kvDtype`) | on |
| `cpu` | none | none |

Free-VRAM budgeting is unchanged (free memory when known, else total with a
reserve). `llama-server` is launched with `-ngl`, `-ctk/-ctv`, `-fa`, `-np` and
`-t` (`default_cpu_threads`, so CPU inference does not oversubscribe SMT);
optional `-b/-ub` batch overrides come only from a configured plan. Multi-GPU
uses upstream's layer split (no forced tensor split).

**Launch environment and OS hints.** For the child process the binary directory
and its runtime tree library directories are prepended to `PATH` (Windows),
`LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS), so companion
DLLs/libraries resolve regardless of cwd; existing `$ORIGIN` paths stay. System
binary discovery stays OS-aware (Windows Program Files/winget, macOS
`/opt/homebrew/bin`, Linux `/usr/local/bin`) and accepts both `llama-server`
and `llama-server.exe`.

**Measurement caveat.** CUDA with `q8_0` KV and flash attention is the measured
launch path; Metal uses the safe `f16` + FA default. The other backends (ROCm,
SYCL, OpenVINO, OpenCL, Snapdragon) are conservative defaults and opt-in —
no benchmarked throughput is claimed for them until measured; promote them with
box evidence rather than defaulting to them.

The probe drives three decisions, not just a label:

- **Runtime asset** — `core/runners/llama_release.py` selects the matching
  asset from the matrix above; an acquired cached CPU runtime on a GPU host is
  upgraded and its device proved before adoption (`accelerator: "cpu"` remains
  explicit).
- **Launch plan** — `core/runners/context_plan.py` plans context against
  **free** VRAM when known (falling back to total with a reserve) and applies
  the backend's KV/FA defaults; `core/runners/llamacpp.py` receives the plan
  flags and `-t <physical cores>`.
- **Device-use proof** — after launch the manager checks `/props` / device
  evidence; a GPU host that ends up on a CPU build or zero offload surfaces a
  `deviceWarning` in the launch result (and the dashboard shows the applied
  plan, `note` and warning) instead of looking like a healthy GPU launch.

**Status and dashboard fields.** `/api/status` and `/api/runners` carry the
hardware dict (`gpuVendor`, `gpuDriver`, `cudaComputeCap`, `cudaMajor`,
`accelerators`, plus the existing fields) and the applied plan; runtime-acquire
and launch results carry the chosen asset `variant`, `accelerator`,
`requestedAccelerator` and hardware fields where present. The dashboard's
hardware panel shows vendor, driver, compute capability, CUDA major and
detected accelerators; the Runtimes tab's runtime-acquire control lists those
accelerators and shows the chosen variant; the worker plan shows
accelerator/variant when reported. `outfall init --llama-cpp` prints
vendor/backend/driver/compute capability/CUDA major/accelerators and the chosen
asset variant.

**Launch failure diagnostics.** When the post-launch health probe times out or
the runner process exits immediately, the launch error includes the last line
of the runner log (bounded), so a crash or bad flag is visible instead of a
bare timeout.

**Legacy `nGpuLayers: 0` rule (ADR-012 E).** `-1` is auto, `0` explicit CPU,
`>0` partial. A persisted `0` without the explicit marker is treated as a
legacy CPU pin and upgraded to auto (`-1`) on a GPU host, with the note
`nGpuLayers 0 upgraded to auto on a GPU host; set gpuLayersExplicit: true for
CPU-only`. That upgrade applies **only on the `serve --launch` persisted path**
(`from_persisted=True`): a direct `POST /api/runner/launch` with `nGpuLayers: 0`
or a direct `launch(..., n_gpu_layers=0)` stays explicit CPU.
`local.gpuLayersExplicit: true` marks a deliberate CPU-only choice (dashboard
settings set it when you choose 0, and `launch` persists it with the selection);
the default config stays `-1`. The dashboard marks explicit only when the user
changed the layer field or the config already carries the marker, so a loaded
legacy `0` stays upgradeable.

## Smart launch

`POST /api/runner/launch {model, runner?, nCtx?, nGpuLayers?, gpuLayersExplicit?, toolParser?, kvDtype?, tensorParallel?}`
launches a worker on one of the two managed engines:

- `runner: "vllm"` — starts `vllm serve <model>` (a Hugging Face model id or
  directory), waits for `/v1/models` and one probe completion, then patches
  `local.provider: "openai"` with the served URL. Defaults:
  `toolParser: "qwen3_xml"` (pass `""` to omit the tool-call flags), `nCtx`
  from the hardware probe unless given; `kvDtype` and `tensorParallel` are
  optional.
- `runner: "llama.cpp"` (or a `.gguf` model) — serves a GGUF on `llama-server`
  with a plan built from detected hardware: full offload (`-ngl -1`) on any
  GPU backend (CUDA, Metal, Vulkan, ROCm, SYCL, OpenVINO, OpenCL, Snapdragon),
  `-ngl 0` + conservative ctx on CPU-only, context/KV/FA sized against the
  backend's free-VRAM budget, and `-t` physical cores on CPU. The launch result
  carries `nCtx`, `nGpuLayers`, `kvCacheType`, `flashAttention`, `backend`,
  `gpuBackend`, `gpuVendor`, `gpuDriver`, `cudaMajor`, `accelerators`, `note`
  and `deviceWarning` (and `variant`/`accelerator` where the asset supplied
  them), and the config is patched to `local.provider: "completions"`.

With no `runner`, a GGUF pick goes to llama.cpp and any other model id goes to
vLLM when a `vllm` binary is present (llama.cpp otherwise). The chosen config
is hot-applied through `router.apply_config` — the worker reloads live, no
gateway restart.

`/api/runner/launch` validates `nCtx` (positive integer; booleans, floats and
strings are refused), `nGpuLayers` (`-1` or a non-negative integer), and
`gpuLayersExplicit` (boolean). Supplying `nGpuLayers` without
`gpuLayersExplicit` counts as an explicit choice; omitting both passes no
legacy-zero flag. The applied plan (`nCtx`, `nGpuLayers`, `gpuLayersExplicit`,
`kvCacheType`, `flashAttention`), `note` and `deviceWarning` are surfaced in
the `/api/runners` snapshot worker and in `/api/status`'s `worker` dict, and
`outfall serve --launch` prints the plan, note and any device warning on
stderr. Each launch persists `gpuLayersExplicit` with the selection so the next
`serve --launch` keeps a deliberate CPU pin.

## Remote provider constraints, errors and config compatibility

These paths live outside the runner layer but share the local/remote launch
surface (`python/src/outfall/providers/`):

- **Pinned temperature is a provider constraint.** A provider's `temperature`
  config value is always sent and **wins over any caller-supplied
  temperature**. Some hosts accept only one value (SubQ Savant requires
  `temperature: 1.0`); a caller's `0.2` or the default `0.1` earns a 400.
  Without a pinned provider value the caller's value is sent; OpenAI-compatible
  providers fall back to `0.1`, and Anthropic omits the field unless pinned or
  caller-set.
- **Provider error bodies surface, bounded.** On a non-2xx response both
  OpenAI-compatible and Anthropic providers read a bounded slice of the body,
  extract the JSON `error.message` (or a plain-text body, nested `error`
  objects, top-level `message`/`detail`/`msg`), collapse control characters
  and raise `HTTP <status>: <message>` (bounded to 512 chars, never request
  headers). Secret scrubbing is defense in depth before the text goes
  anywhere — providers echo keys back (OpenAI's 401 repeats the presented
  key): the exact configured key values for every provider account are
  scrubbed **before** the detector runs and again **after** it. Matching is
  case-insensitive, so an uppercased echo of a mixed-case key is scrubbed
  with the same placeholder label. Scrubbing first means a partial detector
  match can never strand a key suffix behind a placeholder; short configured
  keys match on token boundaries and a 16+ character truncated prefix is
  scrubbed at a token start even when followed by more key-like characters.
  Credential-shaped values the detector recognizes are redacted to
  `[REDACTED:<label>]` (covering `sk-`/`pk-`/`rk-`/`gk-` plus Groq `gsk_`,
  Cerebras `csk-`, xAI `xai-`, Perplexity `pplx-`, NVIDIA `nvapi-`, Fireworks
  `fw_`, Jina `jina_` and Replicate `r8_`). Those family rules are tightened
  to realistic key bodies — long key-alphabet runs — so word-like
  hyphen/underscore or CamelCase identifiers and model names in any case, such
  as `xai-grok-4-fast-reasoning-0709`, `pplx-Sonar-Reasoning-Pro-Online`,
  `csk-ProviderConfigurationParser` and `jina_EmbeddingModelIdentifierV2`,
  are left alone. Unprefixed key formats (Mistral, Together, Cohere, private
  hosts) are covered by exact configured scrubbing. Thus `lastError`,
  `/api/status`, the registry log, the exception detail, the crossing result,
  the failed `remote` request-log row, the returned text and the `error`
  event carry placeholders instead of the secret.
- **4xx errors do not poison an account.** A 400/404/422 failure (`other`
  class) is recorded in `lastError`/`lastFailureClass` and counters, but does
  **not** degrade the account or start a cooldown: the next model or fallback
  target on the same provider is still attempted instead of failing with
  `Every account in backoff`. Auth (401/403), rate-limit (429), server (5xx)
  and transport failures keep their backoff ramps and cooldowns.
- **Config key aliases warn instead of silently ignoring.** `delegation.crossingLogPath`
  is moved to `privacy.crossingLogPath`; top-level `decisions` becomes
  `decisionLog`; `knowledge.path` becomes `knowledge.dir`. The canonical key
  wins when both are present, the misplaced key is dropped, and a warning is
  printed to stderr.

## Endpoints (auth: same bearer/x-api-key/?token= as the rest; read-only
gateways get 403 on every POST)

| method | path                    | body / notes                                       |
|--------|-------------------------|----------------------------------------------------|
| GET    | `/api/runners`          | snapshot: hardware, runners, models, tasks, worker |
| GET    | `/api/models`           | unified model library                              |
| POST   | `/api/models/download`  | `{repo, file}` → HuggingFace GGUF (task)           |
| POST   | `/api/models/convert`   | `{repo, quant}` → unsloth → GGUF (task)            |
| POST   | `/api/models/upload`    | multipart `.gguf` from the browser (40 GB cap)     |
| POST   | `/api/runtime/acquire`  | `{accelerator?, build?, download?}` → get and prove a `llama-server`; `accelerator` accepts `cuda`, `cuda-13`, `cuda-13.5`, `cuda-12`, `cuda-12.8`, `cuda-12.4`, `sycl`, `sycl-fp16`, `sycl-fp32`, `openvino`, `rocm`, `hip`, `rocm-10.0`, `opencl`, `adreno`, `opencl-adreno`, `snapdragon`, `vulkan`, `metal`, `cpu` |
| POST   | `/api/runner/launch`    | `{model, runner?, nCtx?, nGpuLayers?, gpuLayersExplicit?, toolParser?, kvDtype?, tensorParallel?}` smart launch (`runner`: `vllm` or `llama.cpp`) |
| POST   | `/api/runner/stop`      | stop the managed vLLM / llama.cpp server           |
| POST   | `/api/runners/boot`     | `{runner}` validate the `vllm` or `llama-server` binary |
| GET    | `/api/runners/log?runner=vllm\|llama.cpp` | tail the managed engine log — survives the process |
| GET    | `/api/codespace`        | live inventory: `gh`, codespaces, tunnel (network) |
| POST   | `/api/codespace/up`     | `{codespace?, repo?, machine?, idleTimeout?, modelUrl?, modelId?, llamaBuild?, llamaTarball?, nCtx?, remotePort?, localPort?, create?}` → task |
| POST   | `/api/codespace/down`   | `{stop?, delete?}` · `delete` needs `x-confirm-danger` |
| GET    | `/api/codespace/log`    | remote `llama-server.log` + the runner's own trace  |

Long operations (download/convert/acquire/codespace-up) return immediately and
report progress in the `tasks` ledger inside the snapshot; the SPA renders them
as progress bars. Task statuses: `queued → downloading/converting/starting →
done|error`.

## Codespace worker host

A fourth "runner" that is not on this machine. Any box with an authenticated
`gh` can host the worker model in a GitHub Codespace: the gateway creates or
reuses one, installs llama.cpp + the GGUF there, starts `llama-server` on
loopback, and forwards that port back to a free local port. The router is then
pointed at `http://127.0.0.1:<local>/v1` with `provider: "completions"` — the
same worker stack, just 2 compute-hours away.

- **Reuse first.** `$HOME` persists across stop/start, so the 2.4 GB model is
  downloaded once per codespace, ever. `up` starts a stopped codespace over the
  REST API, bootstraps in an idempotent shell script, then opens the tunnel and
  *only then* patches `config.local` — runtime-only, like every launch path: the
  config *file* stays the user's.
- **The bootstrap is idempotent and context-aware.** It reuses a running
  server only if the `/props` context matches what was asked for; otherwise it
  restarts it. A live server with the wrong context would silently truncate
  turns the router's context guard had already allowed.
- **The context default is the model's window, not a capacity knob.** `nCtx`
  defaults to **4096**, phi4-mini's `rope.scaling.original_context_length`.
  Above it llama.cpp stops using Phi's short-rope factors and picks the
  long-rope ones (`llama_model::get_rope_factors`) — a different positional
  encoding. Measured with identical prompt bytes on b11724 (the pin at the
  time) and the same GGUF: n_ctx 4096 → the canonical call 15/15, 4097 → prose
  0/3, 8192 → prose 0/20; through the gateway itself, `tool_calls` at 4096 and
  prose at 8192. Re-check on b13710 before trusting a larger `nCtx` — until
  then the cliff is measured on b11724 only. A larger `nCtx` is still allowed —
  another GGUF or a fine-tune may be fine up there — but the task detail says
  what it measured, because a worker host whose calls quietly stop being calls
  is worse than a smaller context.
- **Cost.** A 2-core box bills 2 core-hours per hour (free tier: 120/month), so
  `down` defaults to stopping the codespace, and `create` defaults to
  `--idle-timeout 30m`. Deleting is the only irreversible option here.
- **Three `gh` quirks are load-bearing** (measured, gh 2.46):
  `gh cs ssh` returns exit code 0 for a remote failure; an inline command makes
  it swallow the first output line; and it *hangs* rather than failing or
  starting a stopped codespace. So scripts are piped on stdin, report their own
  status in an `OF:EXIT:<code>` marker the runner parses, and waking a codespace
  goes through `POST /user/codespaces/{name}/start` + state polling.
- **Tests never touch the network.** `tests/codespace_test.py` puts a fake `gh`
  on disk that records every invocation, keeps a codespace inventory, and
  *executes the SSH script locally* against loopback stand-ins — so the
  bootstrap script itself (idempotency, context read-back, exit marker) is
  under test, and a stray external URL fails fast instead of downloading GBs.

## Colab worker host

The codespace pattern on a Google Colab GPU, in one pasted cell:
[`kaggle/colab_worker.py`](../kaggle/colab_worker.py). The same shape —
pinned build `b13710`, the default `modelUrl`, context 4096, the `/props`
read-back, a smoke generation — with the transport and the accelerator gate
done differently because Colab's runtime is different (the cell pins the Linux
x64 CUDA 12.8 build and its `cudart` companion for `b13710`):

- **A cloudflared quick tunnel instead of `gh cs ports forward`.** Colab has
  no inbound network at all (`relay_worker.py`'s docstring records the Kaggle
  comparison), so the tunnel is public and `llama-server --api-key` closes it:
  the cell prints the token as the `apiKey` in its WORKER CONNECT block, and
  the completions host already sends the bearer header (`completion_host_test`
  pins it). A token is what stands between the endpoint and everyone else on
  the internet for that session.
- **The accelerator gate runs by hand.** A CUDA build that cannot see its
  device starts, answers `/health` and generates — on the CPU, at the measured
  2.7 tok/s, with no error anywhere. The cell fetches the companion
  `cudart-llama-…`, runs `--list-devices`, and refuses to print a URL unless a
  CUDA device is named (llama_release's probe, run where no product code
  could). `OUTFALL_FORCE_CPU=1` accepts the slow path explicitly. The
  cell's asset chooser is tested against the same real-b13710 fixture the
  product's resolver is (`colab_worker_test.py`).
- **Handoff prints both dialects.** The dashboard's WORKER CONNECT box reads
  `model`; a config file merge reads `modelPath` — `connect_endpoint` 400s a
  missing `model`, so the cell prints each in its own shape rather than one
  block that works in neither.
- **The exec channel is the fragile part, not the VM.** Measured 2026-11-09:
  a cell whose work takes tens of minutes (downloads + model load) can lose the
  kernel connection ("Connection was lost") while its processes keep running
  on the VM — the local `colab exec` looks stalled with no output. Recover
  server-side state through the file API instead: `colab ls`/`colab download`
  need no kernel and `ps -eo args` shows the live server and tunnel; restart
  cloudflared detached (`nohup setsid … > cloudflared.log &`) so the cell
  returns instantly, then read the URL out of the log. Keep long cells to
  detached launches; treat the exec return value as a convenience, never the
  record.

Differences from the *adapter A/B* path in [`kaggle/relay_worker.py`](../kaggle/relay_worker.py):
that relay serves `transformers` and forwards messages through the model's chat
template — useful for comparing adapters against held-out tags, useless for
protocol measurement (no tool grammar, no `render_worker_prompt()` bytes), and
now bearer-gated the same way. The Colab cell is the arrangement the
worker-contract numbers describe; `relay_worker.py` is the one they don't.

## Dashboard

`/dashboard` now serves the bundled command center (`gateway/site/` — plain
HTML/CSS/JS, no build step). Layout:

- **runners** — per-runner card: status dot, binary/endpoint, one-click HF
  download / unsloth convert / upload, stop server, and the server log
- **model library** — unified table with per-row `launch`
- **worker** — live config, ctx/gpu controls, reload/stop, detected hardware
  (vendor, backend, driver, CUDA major, available accelerators, total + free
  VRAM, cores, RAM and SIMD) and the applied launch plan (`nCtx`, `nGpuLayers`,
  KV cache, flash attention, accelerator/variant when present, note and any
  `deviceWarning`)
- **runtimes** — runner cards plus the llama.cpp runtime-acquire control: it
  lists the detected accelerators, calls `POST /api/runtime/acquire`, and shows
  the chosen build's `variant` and `accelerator` in the result.
- **event console** — SSE `/api/events` stream with filters (ask / delegate /
  privacy / tool / error)
- **footer** — task progress bars, hardware probe, read-only badge

The old React dashboard is gone from the repo (preserved at tag
`legacy-ts-final`); `gateway/site/` is the only dashboard. Set
`OUTFALL_DASHBOARD_DIR` to a directory to override it.

## Verified end-to-end (dev machine, CPU only)

`acquire a llama-server (or adopt one via OUTFALL_LLAMACPP_BIN) → download a
GGUF (progress 1→100) → launch (CPU probe → ctx 4096, completion probe passes)
→ worker loaded → chat via /v1/chat/completions`

The older trace through an Ollama daemon and `ollama pull` no longer exists.