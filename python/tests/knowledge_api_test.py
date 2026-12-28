"""Knowledge Box control plane + CLI parity (contract §10.5–10.8, B7/B8)."""

from __future__ import annotations

import asyncio
import io
import json
from contextlib import redirect_stdout

import pytest
from fastapi.testclient import TestClient

from outfall.cli import knowledge as knowledge_cli
from outfall.core.knowledge_box import KnowledgeBox
from outfall.core.router import Outfall, RouterDeps
from outfall.gateway.gateway import SCOPE_LLM, SCOPE_READ, ApiKey, LlmGateway

from .helpers import FakeLocal

TOKEN = "kb-test-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _config(tmp_path, **knowledge) -> str:
    tmp_path.mkdir(parents=True, exist_ok=True)
    kcfg = {
        "enabled": True,
        "dir": str(tmp_path / "kb"),
        "share": 0.10,
        "maxEntries": 8,
        "autoPromote": False,
        "capture": True,
        **knowledge,
    }
    cfg = {
        "privacy": {"enabled": True, "mode": "redact"},
        "knowledge": kcfg,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(path)


def _gw(
    tmp_path,
    *,
    read_only: bool = False,
    api_keys: list[ApiKey] | None = None,
    **knowledge,
):
    path = _config(tmp_path, **knowledge)
    router = asyncio.run(Outfall.init(path, RouterDeps(local=FakeLocal(["ok"]), remotes=[])))
    gw = LlmGateway(router, port=0, auth_token=TOKEN, read_only=read_only, api_keys=api_keys)
    return gw, path, router


def _add(client: TestClient, **body):
    payload = {"layer": "fact", "content": "Knowledge API fact.", **body}
    return client.post("/api/knowledge/add", headers=AUTH, json=payload)


def test_api_auth_scopes_and_read_only_gates(tmp_path) -> None:
    keys = [
        ApiKey("llm-only", frozenset({SCOPE_LLM})),
        ApiKey("read-only-key", frozenset({SCOPE_READ})),
    ]
    gw, _path, router = _gw(tmp_path, api_keys=keys)
    try:
        with TestClient(gw.app) as client:
            assert client.get("/api/knowledge/status").status_code == 401
            assert (
                client.get(
                    "/api/knowledge/status", headers={"Authorization": "Bearer llm-only"}
                ).status_code
                == 403
            )
            read_headers = {"Authorization": "Bearer read-only-key"}
            assert client.get("/api/knowledge/status", headers=read_headers).status_code == 200
            assert client.get("/api/knowledge/entries", headers=read_headers).status_code == 200
            assert (
                client.post(
                    "/api/knowledge/add",
                    headers=read_headers,
                    json={"layer": "fact", "content": "x"},
                ).status_code
                == 403
            )
            added = _add(client, content="Read-only probe")
            assert added.status_code == 200
            entry_id = added.json()["entryId"]
            ro_gw, _, ro_router = _gw(tmp_path / "ro", read_only=True)
            try:
                with TestClient(ro_gw.app) as ro_client:
                    assert (
                        ro_client.post(
                            "/api/knowledge/add",
                            headers=AUTH,
                            json={"layer": "fact", "content": "nope"},
                        ).status_code
                        == 403
                    )
                    for path in (
                        f"/api/knowledge/entries/{entry_id}/promote",
                        f"/api/knowledge/entries/{entry_id}/reject",
                        f"/api/knowledge/entries/{entry_id}/rollback",
                        f"/api/knowledge/entries/{entry_id}/forget",
                        "/api/knowledge/import",
                    ):
                        res = ro_client.post(path, headers=AUTH, json={})
                        assert res.status_code == 403, path
                    assert ro_client.get("/api/knowledge/status", headers=AUTH).status_code == 200
            finally:
                asyncio.run(ro_router.stop())
    finally:
        asyncio.run(router.stop())


def test_api_add_list_show_filters_and_no_content_in_list(tmp_path) -> None:
    gw, _path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            first = _add(client, content="Refunds over 500 need approval.", title="Refund rule")
            assert first.status_code == 200
            entry_id = first.json()["entryId"]
            duplicate = _add(client, content="Refunds over 500 need approval.")
            assert duplicate.json()["duplicate"] is True
            critical = _add(client, content="Leaked key AKIAIOSFODNN7EXAMPLE here.")
            assert critical.status_code == 200
            assert critical.json()["captured"] is False
            assert critical.json()["reason"] == "critical_info"
            _add(client, content="A procedure body.", layer="procedure", title="Procedure one")
            _add(client, content="An episode row.", layer="episode", title="Episode one")
            listed = client.get("/api/knowledge/entries", headers=AUTH).json()
            assert listed["total"] == 3
            assert all("content" not in row for row in listed["entries"])
            filtered = client.get(
                "/api/knowledge/entries", params={"layer": "fact"}, headers=AUTH
            ).json()
            assert filtered["total"] == 1 and filtered["entries"][0]["id"] == entry_id
            searched = client.get(
                "/api/knowledge/entries", params={"q": "refunds"}, headers=AUTH
            ).json()
            assert searched["total"] == 1
            detail = client.get(f"/api/knowledge/entries/{entry_id}", headers=AUTH)
            assert detail.status_code == 200
            body = detail.json()
            assert body["entry"]["content"] == "Refunds over 500 need approval."
            assert body["provenance"]["source"] == "manual"
            assert body["history"][0]["version"] == 1
            missing = client.get("/api/knowledge/entries/kb_0000000000000000", headers=AUTH)
            assert missing.status_code == 404
            bad_layer = _add(client, layer="adapter")
            assert bad_layer.status_code == 400
    finally:
        asyncio.run(router.stop())


def test_api_promote_reject_rollback_forget_and_danger_confirm(tmp_path) -> None:
    gw, _path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            entry_id = _add(client, content="Lifecycle fact.").json()["entryId"]
            promoted = client.post(
                f"/api/knowledge/entries/{entry_id}/promote", headers=AUTH, json={}
            )
            assert promoted.status_code == 200
            assert promoted.json()["entry"]["review"] == "promoted"
            assert promoted.json()["entry"]["version"] == 2
            again = client.post(
                f"/api/knowledge/entries/{entry_id}/promote", headers=AUTH, json={}
            )
            assert again.status_code == 409
            assert "promoted" in again.json()["error"]["message"]
            rejected = client.post(
                f"/api/knowledge/entries/{entry_id}/reject", headers=AUTH, json={}
            )
            assert rejected.status_code == 200 and rejected.json()["entry"]["review"] == "rejected"
            cannot_promote = client.post(
                f"/api/knowledge/entries/{entry_id}/promote", headers=AUTH, json={}
            )
            assert cannot_promote.status_code == 409
            assert "rejected" in cannot_promote.json()["error"]["message"]

            no_confirm = client.post(
                f"/api/knowledge/entries/{entry_id}/rollback", headers=AUTH, json={}
            )
            assert no_confirm.status_code == 409
            assert "x-confirm-danger" in no_confirm.json()["error"]["message"]
            rolled = client.post(
                f"/api/knowledge/entries/{entry_id}/rollback",
                headers={**AUTH, "x-confirm-danger": "true"},
                json={},
            )
            assert rolled.status_code == 200
            assert rolled.json()["entry"]["version"] == 4
            no_forget = client.post(
                f"/api/knowledge/entries/{entry_id}/forget", headers=AUTH, json={}
            )
            assert no_forget.status_code == 409
            forgotten = client.post(
                f"/api/knowledge/entries/{entry_id}/forget",
                headers={**AUTH, "x-confirm-danger": "true"},
                json={},
            )
            assert forgotten.status_code == 200
            assert forgotten.json()["entryId"] == entry_id
            assert (
                client.get(f"/api/knowledge/entries/{entry_id}", headers=AUTH).status_code == 404
            )
            status = client.get("/api/knowledge/status", headers=AUTH).json()
            assert status["counts"]["total"] == 0
            assert status["counts"]["tombstones"] == 1
            assert status["storePath"] == str(tmp_path / "kb")
            assert isinstance(status["indexRebuilt"], bool)
    finally:
        asyncio.run(router.stop())


def test_api_events_carry_ids_layer_and_counts_never_text(tmp_path) -> None:
    gw, _path, router = _gw(tmp_path)
    seen: list = []
    unsubscribe = router.on_event(seen.append)
    secret_phrase = "UNIQUE KB EVENT CONTENT PHRASE"
    try:
        with TestClient(gw.app) as client:
            entry_id = _add(client, content=secret_phrase, title="Event fact").json()["entryId"]
            client.post(f"/api/knowledge/entries/{entry_id}/promote", headers=AUTH, json={})
            client.post(f"/api/knowledge/entries/{entry_id}/reject", headers=AUTH, json={})
            client.post(
                f"/api/knowledge/entries/{entry_id}/forget",
                headers={**AUTH, "x-confirm-danger": "true"},
                json={},
            )
            from outfall.gateway.knowledge_api import knowledge_box_for

            box = knowledge_box_for(gw)
            fact = box.capture(layer="fact", content="Retrieved fact.", source="manual")
            box.promote(fact.entry_id or "")
            box.begin_turn("retrieved fact", budget_tokens=800)
        types = [event.type for event in seen]
        for expected in (
            "knowledge_captured",
            "knowledge_promoted",
            "knowledge_rejected",
            "knowledge_forgotten",
            "knowledge_retrieved",
        ):
            assert expected in types, expected
        for event in seen:
            if not event.type.startswith("knowledge_"):
                continue
            payload = event.data
            assert "entryId" in payload and "layer" in payload
            assert any(key in payload for key in ("total", "count", "version"))
            assert secret_phrase not in json.dumps(payload)
        retrieved = [e for e in seen if e.type == "knowledge_retrieved"][-1]
        assert retrieved.data["entryId"] == fact.entry_id
    finally:
        unsubscribe()
        asyncio.run(router.stop())


def test_api_export_import_roundtrip_and_errors(tmp_path) -> None:
    gw, _path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            first = _add(client, content="Exportable API fact.", title="Export fact").json()
            client.post(
                f"/api/knowledge/entries/{first['entryId']}/promote", headers=AUTH, json={}
            )
            candidate = _add(client, content="Candidate API fact.").json()
            export_one = client.get("/api/knowledge/export", headers=AUTH)
            export_two = client.get("/api/knowledge/export", headers=AUTH)
            assert export_one.status_code == 200
            assert export_one.text == export_two.text
            doc = json.loads(export_one.text)
            manifest_ids = [row["id"] for row in doc["manifest"]]
            assert manifest_ids == [first["entryId"]]
            assert candidate["entryId"] not in manifest_ids
            layer_export = client.get(
                "/api/knowledge/export", params={"layer": "procedure"}, headers=AUTH
            ).json()
            assert layer_export["manifest"] == []

            other_gw, _other_path, other_router = _gw(tmp_path / "import-target")
            try:
                with TestClient(other_gw.app) as other:
                    imported = other.post("/api/knowledge/import", headers=AUTH, json=doc)
                    assert imported.status_code == 200
                    assert imported.json()["imported"] == 1
                    status = other.get("/api/knowledge/status", headers=AUTH).json()
                    assert status["counts"]["byReview"]["promoted"] == 1
                    bad = other.post(
                        "/api/knowledge/import",
                        headers=AUTH,
                        json={"schemaVersion": 1, "entries": [], "manifest": [{"id": "kb_1", "layer": "nope"}]},
                    )
                    assert bad.status_code == 400
                    hash_bad = json.loads(json.dumps(doc))
                    hash_bad["entries"][0]["content"] = "tampered"
                    mismatch = other.post("/api/knowledge/import", headers=AUTH, json=hash_bad)
                    assert mismatch.status_code == 400
                    assert "hash" in mismatch.json()["error"]["message"]
            finally:
                asyncio.run(other_router.stop())
    finally:
        asyncio.run(router.stop())


def test_api_config_patch_supports_knowledge_box_fields(tmp_path) -> None:
    gw, _path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            res = client.post(
                "/api/config",
                headers=AUTH,
                json={
                    "knowledge": {
                        "enabled": True,
                        "share": 0.15,
                        "maxEntries": 6,
                        "autoPromote": True,
                        "capture": False,
                    }
                },
            )
            assert res.status_code == 200, res.text
            saved = client.get("/api/config", headers=AUTH).json()["knowledge"]
            assert saved["share"] == 0.15
            assert saved["maxEntries"] == 6
            assert saved["autoPromote"] is True
            assert saved["capture"] is False
            bad = client.post("/api/config", headers=AUTH, json={"knowledge": {"share": 0.5}})
            assert bad.status_code == 400
            assert "share" in bad.json()["error"]["message"]
            bad_entries = client.post(
                "/api/config", headers=AUTH, json={"knowledge": {"maxEntries": 0}}
            )
            assert bad_entries.status_code == 400
    finally:
        asyncio.run(router.stop())


# ---------------------------------------------------------------------------
# CLI parity (B7): same service module, same counts/entries
# ---------------------------------------------------------------------------


def _run_cli(args: list[str], config_path: str) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        asyncio.run(knowledge_cli.main(args, config_path))
    return buf.getvalue()


def test_cli_and_api_agree_on_counts_entries_and_export(tmp_path) -> None:
    gw, config_path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            entry = _add(client, content="CLI parity fact.", title="Parity fact").json()
            client.post(
                f"/api/knowledge/entries/{entry['entryId']}/promote", headers=AUTH, json={}
            )
            _add(client, content="Second candidate fact.", title="Second")
            api_list = client.get("/api/knowledge/entries", headers=AUTH).json()
            api_detail = client.get(
                f"/api/knowledge/entries/{entry['entryId']}", headers=AUTH
            ).json()
            api_export = client.get("/api/knowledge/export", headers=AUTH).text

        cli_list = json.loads(_run_cli(["list", "--json"], config_path))
        assert cli_list["total"] == api_list["total"] == 2
        assert [row["id"] for row in cli_list["entries"]] == [
            row["id"] for row in api_list["entries"]
        ]
        cli_detail = json.loads(_run_cli(["show", entry["entryId"], "--json"], config_path))
        assert cli_detail == api_detail
        assert _run_cli(["export"], config_path) == api_export
        status = client.get("/api/knowledge/status", headers=AUTH).json()
        cli_status = KnowledgeBox(str(tmp_path / "kb")).status()
        assert cli_status["counts"]["total"] == status["counts"]["total"]
        assert cli_status["byReview"] == status["byReview"]
    finally:
        asyncio.run(router.stop())


def test_cli_verbs_cover_add_search_diff_rollback_reject_forget_import(tmp_path) -> None:
    config_path = _config(tmp_path)
    out = _run_cli(
        ["add", "--layer", "fact", "--content", "Initial CLI content.", "--title", "CLI fact", "--json"],
        config_path,
    )
    result = json.loads(out)
    assert result["captured"] is True
    entry_id = result["entryId"]
    assert entry_id in _run_cli(["list"], config_path)
    assert entry_id in _run_cli(["search", "CLI content"], config_path)
    assert "Initial CLI content." in _run_cli(["show", entry_id], config_path)
    assert "promoted" in _run_cli(["promote", entry_id], config_path)
    assert "rolled back" in _run_cli(["rollback", entry_id], config_path)
    KnowledgeBox(str(tmp_path / "kb")).update(entry_id, content="Revised CLI content.")
    assert _run_cli(["diff", entry_id], config_path) != ""
    assert "rejected" in _run_cli(["reject", entry_id], config_path)

    export_path = tmp_path / "export.json"
    assert "exported" in _run_cli(["export", "--out", str(export_path)], config_path)
    doc = json.loads(export_path.read_text(encoding="utf-8"))
    assert doc["manifest"] == []  # rejected entries are not exported

    second_config = _config(tmp_path / "second", dir=str(tmp_path / "kb2"))
    promoted = _run_cli(
        ["add", "--layer", "procedure", "--content", "Step one.", "--trigger", "run"],
        second_config,
    )
    assert "captured" in promoted
    second_id = json.loads(
        _run_cli(
            ["add", "--layer", "fact", "--content", "Import me.", "--json"],
            second_config,
        )
    )
    source_box = KnowledgeBox(str(tmp_path / "kb2"))
    # Promote via CLI so the export contains promoted entries only.
    for row in source_box.list_entries()[0]:
        if row["review"] == "candidate":
            _run_cli(["promote", row["id"]], second_config)
    exported = tmp_path / "export2.json"
    _run_cli(["export", "--out", str(exported)], second_config)
    target_config = _config(tmp_path / "target", dir=str(tmp_path / "kb3"))
    out_import = _run_cli(["import", str(exported)], target_config)
    assert "imported 2" in out_import
    assert "forgotten" in _run_cli(["forget", entry_id], config_path)
    assert second_id  # keep reference for type checkers


def test_read_only_gateway_never_changes_store_on_disk(tmp_path) -> None:
    config_path = _config(tmp_path)
    box = KnowledgeBox(str(tmp_path / "kb"))
    entry = box.capture(layer="fact", content="Untouched fact.", source="manual")
    entry_id = entry.entry_id or ""
    snapshot_before = (tmp_path / "kb" / "facts.jsonl").read_bytes()
    gw = LlmGateway(
        asyncio.run(
            Outfall.init(
                config_path,
                RouterDeps(local=FakeLocal(["ok"]), remotes=[]),
            )
        ),
        port=0,
        auth_token=TOKEN,
        read_only=True,
    )
    try:
        with TestClient(gw.app) as client:
            for path in (
                f"/api/knowledge/entries/{entry_id}/promote",
                f"/api/knowledge/entries/{entry_id}/reject",
                f"/api/knowledge/entries/{entry_id}/rollback",
                f"/api/knowledge/entries/{entry_id}/forget",
            ):
                res = client.post(
                    path, headers={**AUTH, "x-confirm-danger": "true"}, json={}
                )
                assert res.status_code == 403
            assert (
                client.post(
                    "/api/knowledge/add", headers=AUTH, json={"layer": "fact", "content": "x"}
                ).status_code
                == 403
            )
        assert (tmp_path / "kb" / "facts.jsonl").read_bytes() == snapshot_before
    finally:
        asyncio.run(gw.router.stop())


@pytest.mark.parametrize(
    "verb",
    ["list", "search", "show", "add", "import", "export", "promote", "reject", "forget", "diff", "rollback"],
)
def test_cli_verbs_are_advertised_in_usage(verb: str) -> None:
    assert verb in knowledge_cli.USAGE


# ---------------------------------------------------------------------------
# QA follow-up P2/P3 regressions: read-only GET, protected bool, CLI errors
# ---------------------------------------------------------------------------


def test_p2_read_only_gateway_get_never_creates_or_rewrites_store(tmp_path) -> None:
    missing_dir = tmp_path / "never-created-kb"
    config_path = _config(tmp_path, dir=str(missing_dir))
    router = asyncio.run(
        Outfall.init(config_path, RouterDeps(local=FakeLocal(["ok"]), remotes=[]))
    )
    gw = LlmGateway(router, port=0, auth_token=TOKEN, read_only=True)
    try:
        with TestClient(gw.app) as client:
            assert client.get("/api/knowledge/status", headers=AUTH).status_code == 200
            assert client.get("/api/knowledge/entries", headers=AUTH).status_code == 200
            assert client.get("/api/knowledge/export", headers=AUTH).status_code == 200
            assert client.get("/api/knowledge/status", headers=AUTH).json()["storePath"] == str(
                missing_dir
            )
        assert not missing_dir.exists(), "read-only GET created the Knowledge Box directory"

        existing = tmp_path / "existing-kb"
        box = KnowledgeBox(existing)
        entry = box.capture(layer="fact", content="Read-only gate fact.", source="manual")
        box.promote(entry.entry_id or "")
        before = {
            p.relative_to(existing): p.read_bytes()
            for p in existing.rglob("*")
            if p.is_file()
        }
        cfg2_path = _config(tmp_path / "ro2", dir=str(existing))
        router2 = asyncio.run(
            Outfall.init(cfg2_path, RouterDeps(local=FakeLocal(["ok"]), remotes=[]))
        )
        gw2 = LlmGateway(router2, port=0, auth_token=TOKEN, read_only=True)
        try:
            with TestClient(gw2.app) as client:
                assert client.get("/api/knowledge/status", headers=AUTH).status_code == 200
                listed = client.get("/api/knowledge/entries", headers=AUTH).json()
                assert listed["total"] == 1
                assert (
                    client.get(f"/api/knowledge/entries/{entry.entry_id}", headers=AUTH).status_code
                    == 200
                )
                assert client.get("/api/knowledge/export", headers=AUTH).status_code == 200
            after = {
                p.relative_to(existing): p.read_bytes()
                for p in existing.rglob("*")
                if p.is_file()
            }
            assert after == before, "read-only GET rewrote Knowledge Box files"
        finally:
            asyncio.run(router2.stop())
    finally:
        asyncio.run(router.stop())


def test_p3_api_add_rejects_non_bool_protected_and_raw_crossing(tmp_path) -> None:
    gw, _path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            bad = _add(client, content="String protected.", protected="false")
            assert bad.status_code == 400
            assert "protected" in bad.json()["error"]["message"]
            raw_header = client.post(
                "/api/knowledge/add",
                headers={**AUTH, "x-outfall-raw-crossing": "true"},
                json={"layer": "fact", "content": "Raw crossing payload."},
            )
            assert raw_header.status_code == 200
            assert raw_header.json()["captured"] is False
            assert raw_header.json()["reason"] == "raw_crossing"
            raw_body = _add(client, content="Raw crossing body.", rawCrossing=True)
            assert raw_body.json()["captured"] is False
            assert (
                client.get("/api/knowledge/entries", headers=AUTH).json()["total"] == 0
            )
            invalid_expiry = _add(client, content="Bad expiry.", expiresAt="not-a-date")
            assert invalid_expiry.status_code == 400
            assert "expiresAt" in invalid_expiry.json()["error"]["message"]
    finally:
        asyncio.run(router.stop())


def test_p3_cli_add_missing_file_prints_error_shape(tmp_path, capsys) -> None:
    config_path = _config(tmp_path)
    with pytest.raises(SystemExit) as err:
        asyncio.run(
            knowledge_cli.main(
                ["add", "--layer", "fact", "--file", str(tmp_path / "missing.txt")],
                config_path,
            )
        )
    assert err.value.code == 1
    captured = capsys.readouterr()
    assert "outfall knowledge: cannot read" in captured.err
    assert "Traceback" not in captured.err


def test_p3_add_supports_correction_source_via_api_and_cli(tmp_path) -> None:
    gw, config_path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            res = client.post(
                "/api/knowledge/add",
                headers=AUTH,
                json={
                    "layer": "fact",
                    "content": "Correction via API.",
                    "source": "correction",
                    "taskId": "corr-api-1",
                },
            )
            assert res.status_code == 200, res.text
            assert res.json()["captured"] is True
            entry_id = res.json()["entryId"]
            detail = client.get(f"/api/knowledge/entries/{entry_id}", headers=AUTH).json()
            assert detail["provenance"]["source"] == "correction"
            assert detail["provenance"]["taskId"] == "corr-api-1"
            bad = client.post(
                "/api/knowledge/add",
                headers=AUTH,
                json={"layer": "fact", "content": "x", "source": "guide"},
            )
            assert bad.status_code == 400
            assert "source" in bad.json()["error"]["message"]

        cli_out = json.loads(
            _run_cli(
                [
                    "add",
                    "--layer",
                    "fact",
                    "--content",
                    "Correction via CLI.",
                    "--source",
                    "correction",
                    "--task-id",
                    "corr-cli-1",
                    "--json",
                ],
                config_path,
            )
        )
        assert cli_out["captured"] is True
        box = KnowledgeBox(str(tmp_path / "kb"))
        detail = box.get_entry(cli_out["entryId"])
        assert detail["provenance"]["source"] == "correction"
        assert detail["provenance"]["taskId"] == "corr-cli-1"
    finally:
        asyncio.run(router.stop())


def test_p0_cli_and_router_writes_survive_cached_gateway_box(tmp_path) -> None:
    gw, config_path, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            # Gateway view opens first (empty) and stays cached.
            assert client.get("/api/knowledge/status", headers=AUTH).json()["counts"]["total"] == 0
            # A separate CLI process writes into the same store.
            cli_out = _run_cli(
                ["add", "--layer", "fact", "--content", "CLI lesson.", "--json"],
                config_path,
            )
            assert json.loads(cli_out)["captured"] is True
            # Router hook writes through the shared view.
            assert router._capture_knowledge(
                layer="fact",
                content="Router lesson.",
                source="guide",
                task_id="task-router",
            )
            # Gateway write must merge with both, not overwrite from stale state.
            added = _add(client, content="API lesson.")
            assert added.status_code == 200 and added.json()["captured"] is True
            listed = client.get("/api/knowledge/entries", headers=AUTH).json()
            assert listed["total"] == 3, listed
        fresh = KnowledgeBox(str(tmp_path / "kb"))
        rows, total = fresh.list_entries()
        assert total == 3
        contents = {fresh.get_entry(row["id"])["entry"]["content"] for row in rows}
        assert contents == {"CLI lesson.", "Router lesson.", "API lesson."}
    finally:
        asyncio.run(router.stop())
