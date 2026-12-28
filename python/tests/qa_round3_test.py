"""QA round 3 — regression tests for open P1 findings.

Each test fails on the current working tree and states the expected fix:

1. Hybrid nudge / relay placeholders bypass the handover placeholder guard.
   `core/handover.py` refuses only the worker prompt's old placeholder
   (`the task, written for someone who cannot see this machine`). The new
   nudges (`REFUSAL_NUDGE`, `ESCALATION_NUDGE`, `TOOL_FAILURE_NUDGE`) and the
   relay prompt tell the worker to write
   `DELEGATE <a complete brief for a model that cannot see this machine>` or
   `DELEGATE <the next step, written for a model that cannot see this machine>`.
   A weak worker that echoes either line verbatim passes `check_handover`,
   passes `inspect_brief`, is written to the crossing ledger, and spends a
   frontier call on a placeholder instead of the task. Expected: every
   placeholder the prompts/nudges offer is refused as `placeholder_brief`, and
   no provider is called.

2. The round-2 software/virtual GPU filter is incomplete for WMI. Common
   Windows software/virtual display adapters still parse as GPUs, and a full
   probe on a Windows VM with only one of them reports `gpu=True` with
   `gpu_backend="vulkan"`. On that host `acquire()` then selects the Vulkan
   build, fails device proof, and returns `ok=False` without falling back to
   the CPU asset — so first-run setup fails on a CPU-only Windows VM/headless
   host. Expected: these adapters are filtered like VMware/Parsec/Basic
   Display, while a real GPU next to them is still detected.
"""

from __future__ import annotations

import json

import pytest

from outfall.core.handover import check_handover
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.core.runners import hardware

from .helpers import FakeLocal, FakeRemote

TASK = "Design a multi-tenant migration plan for the billing service"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        },
    }
]


def _cfg(tmp_path) -> str:  # noqa: ANN001
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "knowledge": {"dir": str(tmp_path / "knowledge")},
                "privacy": {
                    "enabled": True,
                    "mode": "redact",
                    "blockOnCritical": True,
                    "auditLogPath": str(tmp_path / "audit.jsonl"),
                    "crossingLogPath": str(tmp_path / "crossings.jsonl"),
                },
                "requestLog": {"enabled": True, "path": str(tmp_path / "requests.jsonl")},
            }
        ),
        encoding="utf-8",
    )
    return str(path)


# ---------------------------------------------------------------------------
# 1. P1: placeholders offered by the new prompts/nudges must be refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "brief",
    [
        "<a complete brief for a model that cannot see this machine>",
        "a complete brief for a model that cannot see this machine",
        "a complete brief for a model that cannot see this machine.",
        "<the next step, written for a model that cannot see this machine>",
        "the next step, written for a model that cannot see this machine",
    ],
)
def test_prompt_and_nudge_placeholders_are_not_handovers(brief: str) -> None:
    verdict = check_handover(TASK, brief)
    assert verdict.refused, (
        f"placeholder brief passed the handover guard: {brief!r}"
    )
    assert verdict.reason == "placeholder_brief", verdict.reason


async def test_a_nudge_placeholder_echo_does_not_cross(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(
        [
            "I can't do that.",
            "DELEGATE <a complete brief for a model that cannot see this machine>",
            "I can't do that.",
        ]
    )
    remote = FakeRemote("claude", result="I need the actual task")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat(TASK)
    finally:
        await router.stop()

    assert remote.calls == [], (
        "a nudge placeholder was sent to the frontier as the task"
    )
    assert result.crossed is False
    assert any(
        e.type == "crossing_skipped" and e.data.get("reason") == "placeholder_brief"
        for e in result.events
    ), [e.to_dict() if hasattr(e, "to_dict") else e for e in result.events]


async def test_a_relay_placeholder_echo_does_not_cross(tmp_path) -> None:  # noqa: ANN001
    local = FakeLocal(
        [
            "DELEGATE <the next step, written for a model that cannot see this machine>",
            "ok",
        ]
    )
    remote = FakeRemote("claude", result="plan")
    router = await Outfall.init(_cfg(tmp_path), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "list files"}], ChatMessagesOptions(tools=TOOLS)
        )
    finally:
        await router.stop()

    assert remote.calls == [], (
        "the relay prompt placeholder was borrowed as a plan brief"
    )
    assert result.crossed is False


# ---------------------------------------------------------------------------
# 2. P1: common software/virtual WMI adapters must not be reported as a GPU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "Microsoft Basic Render Driver",
        "Parallels Display Adapter (WDDM)",
        "Standard VGA Graphics Adapter",
        "Remote Desktop Display",
    ],
)
def test_common_software_and_virtual_wmi_adapters_are_not_gpus(name: str) -> None:
    payload = json.dumps([{"Name": name, "AdapterRAM": 0}])
    parsed = hardware._parse_wmi_video(payload)
    assert parsed is None, f"software/virtual WMI adapter reported as a GPU: {parsed}"


def test_windows_probe_with_only_a_virtual_adapter_is_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps([{"Name": "Parallels Display Adapter (WDDM)", "AdapterRAM": 0}])
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "AMD64")
    monkeypatch.setattr(hardware, "_mem_gb", lambda: 16.0)
    monkeypatch.setattr(hardware, "_cpu_cores", lambda: 4)
    monkeypatch.setattr(hardware, "_read_text", lambda path: None)
    monkeypatch.setattr(hardware, "_path_exists", lambda path: False)
    monkeypatch.setattr(hardware, "_nvidia_smi_info", lambda: None)
    monkeypatch.setattr(hardware, "_nvidia_fallback_info", lambda: None)
    monkeypatch.setattr(hardware, "_vulkaninfo_info", lambda: None)
    monkeypatch.setattr(hardware, "_sysfs_vulkan_info", lambda: None)
    monkeypatch.setattr(
        hardware,
        "_wmi_video_info",
        lambda: hardware._parse_wmi_video(payload),
    )
    hw = hardware.probe()
    assert hw.gpu is False and hw.gpu_backend is None, (
        "a CPU-only Windows VM/headless host was reported as a Vulkan GPU"
    )


def test_a_real_wmi_gpu_is_still_detected_next_to_software_adapters() -> None:
    payload = json.dumps(
        [
            {"Name": "Microsoft Basic Render Driver", "AdapterRAM": 0},
            {"Name": "NVIDIA GeForce RTX 3060", "AdapterRAM": 12884901888},
        ]
    )
    parsed = hardware._parse_wmi_video(payload)
    assert parsed is not None
    assert parsed["name"] == "NVIDIA GeForce RTX 3060"
    assert parsed["count"] == 1
