"""Router wiring for the Knowledge Box: retrieval locale, capture hooks, exclusion."""

from __future__ import annotations

import json

from outfall.core.knowledge_box import KnowledgeBox
from outfall.core.router import ChatMessagesOptions, Outfall, RouterDeps
from outfall.gateway.gateway import LlmGateway
from outfall.providers.local.base import GenerateResult

from .helpers import FakeLocal, FakeRemote


def _config(tmp_path, **extra):
    tmp_path.mkdir(parents=True, exist_ok=True)
    body = {
        "privacy": {
            "enabled": True,
            "mode": "redact",
            "blockOnCritical": True,
            "auditLogPath": str(tmp_path / "audit.jsonl"),
        },
        "knowledge": {
            "enabled": True,
            "dir": str(tmp_path / "kb"),
            "share": 0.20,
            "maxEntries": 8,
        },
        **extra,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return str(path)


def _teacher_config(tmp_path, **extra):
    body = {
        "providers": [
            {
                "name": "deepseek",
                "type": "openai-compat",
                "models": ["deepseek-chat"],
                "apiKey": "sk-x",
                "enabled": True,
            }
        ],
        "teacher": {
            "targets": [{"provider": "deepseek", "model": "deepseek-chat"}],
            "maxAsksPerTask": 2,
        },
        **extra,
    }
    return _config(tmp_path, **body)


async def test_guide_success_captures_candidate_and_private_never_does(tmp_path) -> None:
    local = FakeLocal(["never"])
    remote = FakeRemote("deepseek", result="1. Check the weather.\n2. Cite the source.")
    router = await Outfall.init(
        _teacher_config(tmp_path), RouterDeps(local=local, remotes=[remote])
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "find weather in berlin"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert result.text.startswith("[teacher")
        box = KnowledgeBox(tmp_path / "kb")
        rows, total = box.list_entries()
        assert total == 1
        detail = box.get_entry(rows[0]["id"])
        assert detail["entry"]["layer"] == "procedure"
        assert detail["entry"]["review"] == "candidate"
        assert detail["provenance"]["source"] == "guide"
        assert detail["provenance"]["taskId"]
    finally:
        await router.stop()

    private_dir = tmp_path / "private-kb"
    local2 = FakeLocal(["never"])
    remote2 = FakeRemote("deepseek", result="should never be called")
    router2 = await Outfall.init(
        _teacher_config(
            tmp_path / "private",
            knowledge={"enabled": True, "dir": str(private_dir)},
            privacy={"enabled": True, "mode": "redact", "defaultPrivate": True},
        ),
        RouterDeps(local=local2, remotes=[remote2]),
    )
    try:
        res = await router2.chat_messages(
            [{"role": "user", "content": "private ask"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert res.status == 400
        assert remote2.calls == []
        assert not private_dir.exists() or KnowledgeBox(private_dir).status()["counts"]["total"] == 0
        assert router2._capture_knowledge(
            layer="fact", content="model local", source="guide", task_id="t", model="local"
        ) is None
    finally:
        await router2.stop()


async def test_handback_success_captures_outcome_linked_fact(tmp_path) -> None:
    local = FakeLocal(
        [
            "DELEGATE write a haiku about testing",
            "The specialist gave a testing haiku.",
        ]
    )
    remote = FakeRemote("claude", result="Tests run in the dark\none assertion glows")
    router = await Outfall.init(
        _config(
            tmp_path,
            delegation={
                "targets": [],
                "fallback": [],
                "defaults": {"maxCost": 0.1, "maxIterations": 2, "timeoutSec": 30},
                "handback": True,
            },
        ),
        RouterDeps(local=local, remotes=[remote]),
    )
    try:
        await router.chat("poem please")
        box = KnowledgeBox(tmp_path / "kb")
        rows, total = box.list_entries(layer="fact")
        assert total == 1
        detail = box.get_entry(rows[0]["id"])
        assert detail["provenance"]["source"] == "handback"
        assert detail["provenance"]["taskId"]
        assert "testing haiku" in detail["entry"]["content"]
    finally:
        await router.stop()


async def test_promoted_knowledge_reaches_tool_relay_but_stays_local(tmp_path) -> None:
    kb_dir = tmp_path / "kb"
    box = KnowledgeBox(kb_dir)
    marker = "TOOL-RELAY-KNOWLEDGE-MARKER"
    captured = box.capture(
        layer="fact",
        content=f"{marker}: use the zebra checklist before calling a tool.",
        source="manual",
        title="Zebra checklist",
    )
    box.promote(captured.entry_id or "")
    local = FakeLocal([GenerateResult(text="", tool_calls=[])])
    remote = FakeRemote("claude", result="remote must not be called")
    router = await Outfall.init(
        _config(tmp_path), RouterDeps(local=local, remotes=[remote])
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "Check the zebra checklist and list files"}],
            ChatMessagesOptions(
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "bash",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ]
            ),
        )
        prompt = json.dumps(local.prompt_history)
        assert marker in prompt
        assert f"[kb:{captured.entry_id}]" in prompt
        assert remote.calls == []
        assert any(ev.type == "knowledge_retrieved" for ev in result.events)
    finally:
        await router.stop()


async def test_p3_read_only_gateway_turn_creates_no_knowledge_files(tmp_path) -> None:
    kb_dir = tmp_path / "ro-kb"
    router = await Outfall.init(
        _config(tmp_path, knowledge={"enabled": True, "dir": str(kb_dir)}),
        RouterDeps(local=FakeLocal(["local answer"]), remotes=[]),
    )
    gw = LlmGateway(router, port=0, auth_token="t", read_only=True)
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "Tell me about zebras"}]
        )
        assert result.text == "local answer"
        assert not kb_dir.exists(), "a read-only gateway turn created Knowledge Box files"
    finally:
        await gw.close()
        await router.stop()


async def test_p3_ask_turn_does_not_emit_false_retrieved_event(tmp_path) -> None:
    kb_dir = tmp_path / "kb"
    box = KnowledgeBox(kb_dir)
    entry = box.capture(
        layer="fact",
        content="ZEBRA-ASK-MARKER: ask path never injects local knowledge.",
        source="manual",
    )
    box.promote(entry.entry_id or "")
    local = FakeLocal(["never"])
    remote = FakeRemote("deepseek", result="teacher procedure")
    router = await Outfall.init(
        _teacher_config(tmp_path), RouterDeps(local=local, remotes=[remote])
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "tell me about zebra ask marker"}],
            ChatMessagesOptions(target={"mode": "ask"}),
        )
        assert result.text.startswith("[teacher")
        assert not any(ev.type == "knowledge_retrieved" for ev in result.events)
        assert local.prompt_history == []
    finally:
        await router.stop()


async def test_p2_outcome_and_explicit_correction_capture_hooks(tmp_path) -> None:
    router = await Outfall.init(
        _config(tmp_path), RouterDeps(local=FakeLocal(["Paris is the capital."]), remotes=[])
    )
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "capital of France?"}]
        )
        assert result.text == "Paris is the capital."
        correction_id = router.capture_correction(
            "Always mention the methodology with the answer.", task_id="corr-1"
        )
        assert correction_id
        box = KnowledgeBox(tmp_path / "kb")
        episodes, episode_total = box.list_entries(layer="episode")
        assert episode_total == 1
        assert episodes[0]["provenance"]["source"] == "decision"
        assert episodes[0]["provenance"]["taskId"]
        facts, fact_total = box.list_entries(layer="fact")
        assert fact_total == 1
        assert facts[0]["provenance"]["source"] == "correction"
        assert facts[0]["provenance"]["taskId"] == "corr-1"
        episode_detail = box.get_entry(episodes[0]["id"])
        assert "capital of France" not in episode_detail["entry"]["content"]
        # Private/local captures stay excluded at the router hook too.
        assert (
            router._capture_knowledge(
                layer="fact", content="private", source="correction", task_id="t", private=True
            )
            is None
        )
    finally:
        await router.stop()
