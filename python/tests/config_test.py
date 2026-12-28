"""Port of `test/config.test.ts` — ConfigManager behaviour."""

from __future__ import annotations

import json

import pytest

from outfall.core.config import ConfigError, ConfigManager


@pytest.mark.asyncio
async def test_loads_defaults_when_no_config_exists(tmp_path) -> None:
    cfg = await ConfigManager.load(str(tmp_path / "nonexistent.json"))
    assert cfg.local.provider == "openai"
    assert cfg.local.model_path == ""
    assert cfg.local.n_ctx == 16384
    assert cfg.providers == []
    assert cfg.delegation.defaults.max_iterations == 3
    assert cfg.delegation.defaults.max_cost is None
    assert cfg.has_remote_providers is False


@pytest.mark.asyncio
async def test_default_privacy_mode_names_the_mode_that_exists(tmp_path) -> None:
    """A fresh install must not advertise a mode the gate does not have.

    The default was `rewrite`, which since model-based rewriting was removed is
    nothing but a legacy alias for `redact`. So every new install reported
    itself as "rewrite" on `/api/status` and in `outfall status` while running
    deterministic redaction. The literal still validates, for configs written
    before the removal, but nothing new should be written with it.
    """
    cfg = await ConfigManager.load(str(tmp_path / "nonexistent.json"))
    assert cfg.privacy.mode == "redact"


@pytest.mark.asyncio
async def test_loads_and_merges_partial_config_file(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"local": {"modelPath": "llama3.2:1b"}, "delegation": {"defaults": {"maxCost": 0.5}}}))
    cfg = await ConfigManager.load(str(path))
    assert cfg.local.model_path == "llama3.2:1b"
    assert cfg.local.provider == "openai"
    assert cfg.delegation.defaults.max_cost == 0.5
    assert cfg.delegation.defaults.max_iterations == 3


@pytest.mark.asyncio
async def test_loads_a_config_without_max_cost_or_teacher_cap(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "delegation": {"defaults": {"maxIterations": 3, "timeoutSec": 120}},
                "teacher": {"targets": [], "maxAsksPerTask": 2},
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    assert cfg.delegation.defaults.max_cost is None
    assert cfg.teacher is not None and cfg.teacher.max_output_tokens is None


@pytest.mark.asyncio
async def test_loads_a_config_with_explicit_null_caps(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "delegation": {"defaults": {"maxCost": None, "maxIterations": 3, "timeoutSec": 120}},
                "teacher": {"targets": [], "maxOutputTokens": None},
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    assert cfg.delegation.defaults.max_cost is None
    assert cfg.teacher is not None and cfg.teacher.max_output_tokens is None

    path.write_text(json.dumps({"teacher": {"targets": [], "maxOutputTokens": 500}}))
    cfg = await ConfigManager.load(str(path))
    assert cfg.teacher is not None and cfg.teacher.max_output_tokens == 500

    for i, bad in enumerate([0, -1, True, 1.5, "500", float("nan"), float("inf")]):
        bad_path = tmp_path / f"bad-teacher-{i}.json"
        bad_path.write_text(json.dumps({"teacher": {"targets": [], "maxOutputTokens": bad}}))
        with pytest.raises(ConfigError, match="teacher.maxOutputTokens"):
            await ConfigManager.load(str(bad_path))


@pytest.mark.asyncio
async def test_update_allows_absent_clear_and_set_max_cost(tmp_path) -> None:
    cfg = await ConfigManager.load(str(tmp_path / "nonexistent.json"))
    cfg.update({"delegation": {"defaults": {"maxCost": 0.5, "maxIterations": 3, "timeoutSec": 120}}})
    assert cfg.delegation.defaults.max_cost == 0.5
    cfg.update({"delegation": {"defaults": {"maxCost": None, "maxIterations": 3, "timeoutSec": 120}}})
    assert cfg.delegation.defaults.max_cost is None
    cfg.update({"delegation": {"defaults": {"maxIterations": 3, "timeoutSec": 120}}})
    assert cfg.delegation.defaults.max_cost is None
    cfg.update({"teacher": {"targets": [], "maxOutputTokens": None}})
    assert cfg.teacher is not None and cfg.teacher.max_output_tokens is None


@pytest.mark.asyncio
async def test_adds_and_removes_providers(tmp_path) -> None:
    from outfall.contracts import ProviderConfig

    cfg = await ConfigManager.load(str(tmp_path / "nonexistent.json"))
    cfg.add_provider(
        ProviderConfig(type="openai-compat", name="openai", apiKey="sk-test", models=["gpt-4o"], enabled=True)
    )
    assert cfg.has_remote_providers is True
    cfg.add_provider(ProviderConfig(type="anthropic", name="openai", apiKey="x", models=[], enabled=True))
    assert len(cfg.providers) == 1
    assert cfg.providers[0].type == "anthropic"
    cfg.remove_provider("openai")
    assert cfg.providers == []


@pytest.mark.asyncio
async def test_saves_and_reloads_full_config(tmp_path) -> None:
    from outfall.contracts import DelegationTarget, ProviderConfig

    path = tmp_path / "config.json"
    cfg = await ConfigManager.load(str(path))
    cfg.add_provider(
        ProviderConfig(type="anthropic", name="claude", apiKey="sk-ant", models=["claude-sonnet"], enabled=True)
    )
    cfg.add_delegation_target(DelegationTarget(taskPattern="refactor", provider="claude", model="claude-sonnet"))
    await cfg.save()

    reloaded = await ConfigManager.load(str(path))
    assert len(reloaded.providers) == 1
    assert reloaded.providers[0].name == "claude"
    assert reloaded.delegation.targets[0].task_pattern == "refactor"
    assert reloaded.has_remote_providers is True


@pytest.mark.asyncio
async def test_update_patch_api_key_keep_and_clear_semantics(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "type": "openai-compat",
                        "name": "deepseek",
                        "apiKey": "sk-original",
                        "models": ["m"],
                        "enabled": True,
                    }
                ]
            }
        )
    )
    cfg = await ConfigManager.load(str(path))

    # patch without apiKey → keep existing
    cfg.update({"providers": [{"name": "deepseek", "type": "openai-compat", "models": ["m2"], "enabled": True}]})
    assert cfg.providers[0].api_key == "sk-original"

    # explicit null → clear
    cfg.update({"providers": [{"name": "deepseek", "apiKey": None, "type": "openai-compat", "enabled": True}]})
    assert cfg.providers[0].api_key == ""

    # new value → set
    cfg.update({"providers": [{"name": "deepseek", "apiKey": "sk-new", "type": "openai-compat", "enabled": True}]})
    assert cfg.providers[0].api_key == "sk-new"


@pytest.mark.asyncio
async def test_update_local_api_key_semantics(tmp_path) -> None:
    cfg = await ConfigManager.load(str(tmp_path / "nonexistent.json"))
    cfg.update({"local": {"provider": "openai", "modelPath": "qwen2.5:3b", "nCtx": 8192, "apiKey": "sk-x"}})
    assert cfg.local.api_key == "sk-x"
    cfg.update({"local": {"apiKey": None}})
    assert cfg.local.api_key == ""


@pytest.mark.asyncio
async def test_persist_local_selection_writes_selection_not_the_dead_endpoint(tmp_path) -> None:
    """F10: a launch's selection persists; its ephemeral baseUrl does not.

    The live router points at a port this process bound. Writing that port to
    the file leaves a dead URL on the next start; only the fields that choose
    *which* worker runs belong on disk.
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
                }
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    cfg.update(
        {
            "local": {
                "provider": "completions",
                "modelPath": "new.gguf",
                "nCtx": 8192,
                "nGpuLayers": -1,
                "baseUrl": "http://127.0.0.1:51234/v1",
            }
        }
    )
    await cfg.persist_local_selection(
        {
            "provider": "completions",
            "modelPath": "new.gguf",
            "nCtx": 8192,
            "nGpuLayers": -1,
        }
    )
    saved = json.loads(path.read_text())
    assert saved["local"]["modelPath"] == "new.gguf"
    assert saved["local"]["nCtx"] == 8192
    assert saved["local"]["nGpuLayers"] == -1
    assert saved["local"]["baseUrl"] == "http://127.0.0.1:8080/v1"
    assert "51234" not in path.read_text()
    reloaded = await ConfigManager.load(str(path))
    assert reloaded.local.model_path == "new.gguf"
    assert reloaded.local.n_ctx == 8192


@pytest.mark.asyncio
async def test_persist_local_selection_uses_a_placeholder_when_no_file_exists(tmp_path) -> None:
    path = tmp_path / "config.json"
    cfg = await ConfigManager.load(str(path))
    cfg.update(
        {
            "local": {
                "provider": "completions",
                "modelPath": "new.gguf",
                "nCtx": 4096,
                "baseUrl": "http://127.0.0.1:51234/v1",
            }
        }
    )
    await cfg.persist_local_selection(
        {"provider": "completions", "modelPath": "new.gguf", "nCtx": 4096}
    )
    reloaded = await ConfigManager.load(str(path))
    assert reloaded.local.provider == "completions"
    assert reloaded.local.model_path == "new.gguf"
    assert reloaded.local.base_url != "http://127.0.0.1:51234/v1"
    assert reloaded.local.base_url is not None and reloaded.local.base_url.endswith(":8899/v1")


@pytest.mark.asyncio
async def test_loads_a_config_saved_with_a_utf8_bom(tmp_path) -> None:
    """Windows PowerShell 5 and Notepad save UTF-8 with a BOM.

    `serve --config` used to report such a file as unreadable and fall back to
    defaults, silently dropping the user's local model and providers.
    """
    path = tmp_path / "config.json"
    path.write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"local": {"modelPath": "bom.gguf"}}).encode("utf-8")
    )
    cfg = await ConfigManager.load(str(path))
    assert cfg.local.model_path == "bom.gguf"


@pytest.mark.asyncio
async def test_persist_local_selection_keeps_base_url_from_a_bom_config(tmp_path) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {
                "local": {
                    "provider": "completions",
                    "modelPath": "a.gguf",
                    "nCtx": 4096,
                    "baseUrl": "http://127.0.0.1:9000/v1",
                }
            }
        ).encode("utf-8")
    )
    cfg = await ConfigManager.load(str(path))
    await cfg.persist_local_selection({"modelPath": "b.gguf"})
    reloaded = await ConfigManager.load(str(path))
    assert reloaded.local.model_path == "b.gguf"
    assert reloaded.local.base_url == "http://127.0.0.1:9000/v1"


@pytest.mark.asyncio
async def test_loads_misplaced_config_paths_via_aliases_with_warnings(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Evidence configs used delegation.crossingLogPath, decisions and knowledge.path."""
    path = tmp_path / "config.json"
    crossings = str(tmp_path / "crossings.jsonl")
    decisions = str(tmp_path / "decisions.jsonl")
    knowledge = str(tmp_path / "knowledge")
    path.write_text(
        json.dumps(
            {
                "delegation": {"crossingLogPath": crossings},
                "decisions": {"path": decisions},
                "knowledge": {"path": knowledge},
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    err = capsys.readouterr().err
    assert cfg.privacy is not None
    assert cfg.privacy.crossing_log_path == crossings
    assert cfg.decision_log is not None and cfg.decision_log.path == decisions
    assert cfg.knowledge is not None and cfg.knowledge.dir == knowledge
    assert "delegation.crossingLogPath" in err and "privacy.crossingLogPath" in err
    assert "decisions" in err and "decisionLog" in err
    assert "knowledge.path" in err and "knowledge.dir" in err
    saved = cfg.as_dict()
    assert "decisions" not in saved
    assert isinstance(saved["delegation"], dict) and "crossingLogPath" not in saved["delegation"]
    assert isinstance(saved["knowledge"], dict) and "path" not in saved["knowledge"]


@pytest.mark.asyncio
async def test_canonical_path_wins_when_alias_and_canonical_are_both_set(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "delegation": {"crossingLogPath": "/x/deleg"},
                "privacy": {"crossingLogPath": "/x/privacy"},
                "decisions": {"path": "/x/dec"},
                "decisionLog": {"path": "/x/canonical"},
                "knowledge": {"path": "/x/kpath", "dir": "/x/kdir"},
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    err = capsys.readouterr().err
    assert cfg.privacy is not None and cfg.privacy.crossing_log_path == "/x/privacy"
    assert cfg.decision_log is not None and cfg.decision_log.path == "/x/canonical"
    assert cfg.knowledge is not None and cfg.knowledge.dir == "/x/kdir"
    assert "ignored" in err
    assert "delegation.crossingLogPath" in err
    assert "decisions" in err
    assert "knowledge.path" in err
    saved = cfg.as_dict()
    assert "decisions" not in saved
    assert "crossingLogPath" not in saved["delegation"]
    assert "path" not in saved["knowledge"]


@pytest.mark.asyncio
async def test_canonical_paths_do_not_warn(tmp_path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "privacy": {"crossingLogPath": str(tmp_path / "c.jsonl")},
                "decisionLog": {"path": str(tmp_path / "d.jsonl")},
                "knowledge": {"dir": str(tmp_path / "k")},
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    err = capsys.readouterr().err
    assert cfg.privacy is not None and cfg.privacy.crossing_log_path == str(tmp_path / "c.jsonl")
    assert cfg.decision_log is not None and cfg.decision_log.path == str(tmp_path / "d.jsonl")
    assert cfg.knowledge is not None and cfg.knowledge.dir == str(tmp_path / "k")
    assert err == ""


@pytest.mark.asyncio
async def test_aliased_paths_are_saved_canonically_and_do_not_warn_again(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Saving after an aliased load must not drop or rewrite the canonical value."""
    path = tmp_path / "config.json"
    crossings = str(tmp_path / "crossings.jsonl")
    decisions = str(tmp_path / "decisions.jsonl")
    knowledge = str(tmp_path / "knowledge")
    path.write_text(
        json.dumps(
            {
                "delegation": {"crossingLogPath": crossings},
                "decisions": {"path": decisions},
                "knowledge": {"path": knowledge},
            }
        )
    )
    cfg = await ConfigManager.load(str(path))
    assert capsys.readouterr().err != ""
    await cfg.save()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "decisions" not in raw
    assert "crossingLogPath" not in raw["delegation"]
    assert "path" not in raw["knowledge"]
    assert raw["privacy"]["crossingLogPath"] == crossings
    assert raw["decisionLog"]["path"] == decisions
    assert raw["knowledge"]["dir"] == knowledge
    reloaded = await ConfigManager.load(str(path))
    assert capsys.readouterr().err == ""
    assert reloaded.privacy is not None and reloaded.privacy.crossing_log_path == crossings
    assert reloaded.decision_log is not None and reloaded.decision_log.path == decisions
    assert reloaded.knowledge is not None and reloaded.knowledge.dir == knowledge


@pytest.mark.asyncio
async def test_outfall_init_and_apply_config_keep_aliased_paths(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A router built from an aliased config uses the canonical paths, and a
    later apply_config/save keeps them."""
    from outfall.core.router import Outfall, RouterDeps

    from .helpers import FakeLocal

    path = tmp_path / "config.json"
    crossings = str(tmp_path / "crossings.jsonl")
    decisions = str(tmp_path / "decisions.jsonl")
    knowledge = str(tmp_path / "knowledge")
    path.write_text(
        json.dumps(
            {
                "delegation": {"crossingLogPath": crossings},
                "decisions": {"path": decisions},
                "knowledge": {"path": knowledge},
            }
        )
    )
    router = await Outfall.init(
        str(path), RouterDeps(local=FakeLocal(["ok"]))
    )
    try:
        assert capsys.readouterr().err != ""
        assert router.crossings.path == crossings
        assert router.config.privacy is not None
        assert router.config.privacy.crossing_log_path == crossings
        assert router.config.knowledge is not None and router.config.knowledge.dir == knowledge
        assert router.decisions.path == decisions
        await router.apply_config({"style": {"worker": "none"}})
        assert router.crossings.path == crossings
        assert router.decisions.path == decisions
        await router.config.save()
    finally:
        await router.stop()
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "decisions" not in raw
    assert "crossingLogPath" not in raw["delegation"]
    assert "path" not in raw["knowledge"]
    assert raw["privacy"]["crossingLogPath"] == crossings
    assert raw["decisionLog"]["path"] == decisions
    assert raw["knowledge"]["dir"] == knowledge
