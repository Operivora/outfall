"""QA adversarial regression probes for the 0.4.0 Knowledge Box (slice B).

Each test here fails on the 0.4.0 build as handed over and passes once the
corresponding P0/P1 finding is fixed. They are hermetic: tmp_path only, no
network, no daemon.

Covered findings:
- P0 path safety: import meta.slug escapes the store (``../``, absolute,
  ``..`` overwriting the store manifest) and symlink pack dirs are followed by
  forget, deleting files outside the store.
- P1 privacy filter: ``POST /api/knowledge/add`` ignores the private marker,
  ``privacy.defaultPrivate`` and ``model: local`` — it must apply the same
  deterministic filter as ``capture`` (contract §10.3/§10.5).
- P1 import filter: ``import_manifest`` stores >8 KB content, critical secrets
  and unredacted high PII, bypassing the capture filter and the content cap.
- P1 turn integration: a promoted entry is never injected into a local turn
  (no snapshot / citation / ``knowledge_retrieved`` event) and router hooks
  from real turns are absent.
- P1 auth scope: a read-scoped key can fetch the full control token from
  ``GET /api/connect`` and thereby mutate the control plane.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path

from fastapi.testclient import TestClient

from outfall.contracts.knowledge import (
    SCHEMA_VERSION,
    compute_content_hash,
    compute_entry_id,
)
from outfall.core.knowledge_box import (
    EntryNotFoundError,
    KnowledgeBox,
    KnowledgeBoxError,
)
from outfall.core.router import Outfall, RouterDeps
from outfall.gateway.gateway import (
    SCOPE_READ,
    ApiKey,
    LlmGateway,
)

from .helpers import FakeLocal, FakeRemote

TOKEN = "qa-knowledge-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _entry(
    layer: str,
    content: str,
    *,
    meta: dict | None = None,
    review: str = "promoted",
    sensitivity: str = "internal",
    title: str = "QA entry",
) -> dict:
    return {
        "id": compute_entry_id(layer, "global", content),
        "layer": layer,
        "scope": "global",
        "review": review,
        "version": 1,
        "sensitivity": sensitivity,
        "provenance": {"source": "manual", "at": "2026-12-18T00:00:00Z"},
        "contentHash": compute_content_hash(content),
        "expiresAt": None,
        "protected": False,
        "content": content,
        "title": title,
        "trigger": "",
        "tags": [],
        "meta": meta or {},
        "seenCount": 1,
        "firstSeenAt": "2026-12-18T00:00:00Z",
        "lastSeenAt": "2026-12-18T00:00:00Z",
    }


def _package(entry: dict) -> dict:
    return {
        "schemaVersion": SCHEMA_VERSION,
        "entries": [entry],
        "manifest": [
            {
                "id": entry["id"],
                "layer": entry["layer"],
                "contentHash": entry["contentHash"],
                "version": entry.get("version", 1),
            }
        ],
    }


def _import_tolerant(box: KnowledgeBox, payload: dict) -> object | None:
    """Import that accepts a validation rejection (either drop or 400 is OK)."""
    try:
        return box.import_manifest(payload)
    except KnowledgeBoxError:
        return None


def _gw(
    tmp_path: Path,
    *,
    knowledge_dir: Path | None = None,
    privacy: dict | None = None,
    api_keys: list[ApiKey] | None = None,
    auth_token: str = TOKEN,
):
    cfg = {
        "privacy": {"enabled": True, "mode": "redact", **(privacy or {})},
        "knowledge": {"enabled": True, "dir": str(knowledge_dir or (tmp_path / "kb"))},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    router = asyncio.run(
        Outfall.init(str(path), RouterDeps(local=FakeLocal(["ok"]), remotes=[]))
    )
    gw = LlmGateway(
        router,
        port=0,
        auth_token=auth_token,
        read_only=False,
        api_keys=api_keys,
    )
    return gw, router


def _assert_not_captured(res) -> None:
    if res.status_code == 200:
        assert res.json().get("captured") is False, res.json()
    else:
        assert res.status_code in (400, 403, 409), res.text


# ---------------------------------------------------------------------------
# P0 — path safety: slugs and symlinks cannot escape the store
# ---------------------------------------------------------------------------


def test_p0_import_slugs_cannot_escape_store_or_lose_entries(tmp_path) -> None:
    root = tmp_path / "kb"
    box = KnowledgeBox(root)

    # `../` procedure slug must not write outside the store.
    proc_content = "QA traversal procedure body."
    proc_entry = _entry("procedure", proc_content, meta={"slug": "../../escaped_proc"})
    _import_tolerant(box, _package(proc_entry))
    assert not (tmp_path / "escaped_proc.md").exists(), "procedure slug escaped the store"

    # Absolute pack slug must not create/write an arbitrary directory.
    abs_dir = tmp_path / "absolute_pack_target"
    pack_content = "QA traversal pack body."
    pack_entry = _entry("pack", pack_content, meta={"slug": str(abs_dir)})
    _import_tolerant(box, _package(pack_entry))
    assert not (abs_dir / "manifest.json").exists(), "absolute pack slug wrote outside store"
    assert not (abs_dir / "docs" / "content.md").exists(), "absolute pack slug wrote outside store"

    # `..` pack slug must not overwrite the store root manifest.
    dot_content = "QA dotdot pack body."
    dot_entry = _entry("pack", dot_content, meta={"slug": ".."})
    _import_tolerant(box, _package(dot_entry))
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert "schemaVersion" in manifest, "pack slug '..' overwrote the store manifest"

    # Nothing accepted is silently lost on reopen: in-memory counts must match
    # what the plain-file source contains after a fresh open.
    reopened = KnowledgeBox(root)
    assert reopened.status()["counts"]["total"] == box.status()["counts"]["total"]


def test_p0_forget_does_not_follow_symlink_pack_outside_store(tmp_path) -> None:
    root = tmp_path / "kb"
    target = tmp_path / "outside" / "sym"
    target.mkdir(parents=True)
    (target / "victim.txt").write_text("do not delete", encoding="utf-8")

    content = "QA symlink pack content."
    entry = _entry("pack", content, meta={"slug": "sym"})
    (target / "manifest.json").write_text(json.dumps(entry), encoding="utf-8")
    (target / "docs").mkdir()
    (target / "docs" / "content.md").write_text(content + "\n", encoding="utf-8")

    (root / "packs").mkdir(parents=True)
    (root / "packs" / "sym").symlink_to(target, target_is_directory=True)

    box = KnowledgeBox(root)
    # Refusing to load a symlinked pack is an acceptable fix too.
    with contextlib.suppress(EntryNotFoundError):
        box.forget(entry["id"])
    assert (target / "victim.txt").exists(), "forget followed a symlink and deleted outside store"
    assert (target / "manifest.json").exists(), "forget followed a symlink and deleted outside store"


# ---------------------------------------------------------------------------
# P1 — privacy filter on the control plane: private/local turns never captured
# ---------------------------------------------------------------------------


def test_p1_api_add_never_captures_private_or_local_turns(tmp_path) -> None:
    gw, router = _gw(tmp_path)
    try:
        with TestClient(gw.app) as client:
            cases = [
                (
                    {"x-outfall-private": "true"},
                    {"layer": "fact", "content": "QA private header turn text."},
                ),
                (
                    {},
                    {
                        "layer": "fact",
                        "content": "QA private body marker turn text.",
                        "outfall": {"private": True},
                    },
                ),
                (
                    {},
                    {"layer": "fact", "content": "QA model local turn text.", "model": "local"},
                ),
            ]
            for headers, body in cases:
                res = client.post(
                    "/api/knowledge/add",
                    headers={**AUTH, **headers},
                    json=body,
                )
                _assert_not_captured(res)
            listed = client.get("/api/knowledge/entries", headers=AUTH).json()
            assert listed["total"] == 0, listed["entries"]
    finally:
        asyncio.run(router.stop())


def test_p1_api_add_never_captures_when_default_private(tmp_path) -> None:
    gw, router = _gw(tmp_path, privacy={"defaultPrivate": True})
    try:
        with TestClient(gw.app) as client:
            res = client.post(
                "/api/knowledge/add",
                headers=AUTH,
                json={"layer": "fact", "content": "QA default-private turn text."},
            )
            _assert_not_captured(res)
            listed = client.get("/api/knowledge/entries", headers=AUTH).json()
            assert listed["total"] == 0
    finally:
        asyncio.run(router.stop())


# ---------------------------------------------------------------------------
# P1 — import must honour the content cap and deterministic privacy filter
# ---------------------------------------------------------------------------


def test_p1_import_enforces_cap_critical_drop_and_high_redaction(tmp_path) -> None:
    root = tmp_path / "kb"
    box = KnowledgeBox(root)

    secret = "AKIAIOSFODNN7EXAMPLE"
    critical_entry = _entry("fact", f"The AWS key is {secret} and must rotate.")
    big_entry = _entry("fact", "Z" * 9000)
    for entry in (critical_entry, big_entry):
        result = _import_tolerant(box, _package(entry))
        if result is not None:
            assert result.imported == 0 and result.updated == 0, entry["content"][:20]
    assert box.status()["counts"]["total"] == 0, "critical or >8 KB import was stored"

    email = "alice@example.com"
    high_entry = _entry("fact", f"Escalate refunds to {email} for approval.")
    result = _import_tolerant(box, _package(high_entry))
    if result is not None and result.imported:
        stored = box.get_entry(high_entry["id"])["entry"]["content"]
        assert email not in stored, "high PII imported without redaction"

    on_disk = "".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in root.rglob("*")
        if p.is_file() and p.name != "index.sqlite"
    )
    assert secret not in on_disk


# ---------------------------------------------------------------------------
# P1 — retrieval is injected into a turn, cited, and never crosses
# ---------------------------------------------------------------------------


async def test_p1_promoted_knowledge_reaches_local_turn_and_never_crosses(tmp_path) -> None:
    kb_dir = tmp_path / "kb"
    marker = "KNOWLEDGE-RETRIEVED-MARKER-7f3a"
    box = KnowledgeBox(kb_dir)
    captured = box.capture(
        layer="fact",
        content=f"{marker}: the Q3 zebra methodology requires sampling notes.",
        source="manual",
        title="Zebra methodology",
    )
    assert captured.captured and captured.entry_id
    box.promote(captured.entry_id)

    cfg = {
        "privacy": {"enabled": True, "mode": "redact"},
        "knowledge": {"enabled": True, "dir": str(kb_dir), "share": 0.20, "maxEntries": 8},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")

    local = FakeLocal(["DELEGATE explain the Q3 zebra methodology in three bullets"])
    remote = FakeRemote("claude")
    router = await Outfall.init(str(path), RouterDeps(local=local, remotes=[remote]))
    try:
        result = await router.chat_messages(
            [{"role": "user", "content": "Tell me about the zebra methodology"}]
        )
        prompt = json.dumps(local.prompt_history)
        assert marker in prompt, "promoted Knowledge Box entry was not injected into the turn"
        assert f"[kb:{captured.entry_id}]" in prompt, "retrieved entry was not cited"

        retrieved_events = [e for e in result.events if e.type == "knowledge_retrieved"]
        assert retrieved_events, "knowledge_retrieved event was not emitted for the turn"
        for event in retrieved_events:
            assert marker not in json.dumps(event.data), "event payload leaked entry text"

        assert remote.calls, "worker brief was not delegated"
        sent = "\n".join(str(m.get("content", "")) for m in remote.calls[0]["messages"])
        assert marker not in sent, "retrieved knowledge leaked into the outbound crossing payload"
    finally:
        await router.stop()


# ---------------------------------------------------------------------------
# P1 — auth scope: read key must not be able to fetch the full control token
# ---------------------------------------------------------------------------


def test_p1_read_scoped_key_cannot_fetch_full_control_token(tmp_path) -> None:
    keys = [ApiKey("reader", frozenset({SCOPE_READ}))]
    gw, router = _gw(tmp_path, api_keys=keys, auth_token="full-control-token")
    try:
        with TestClient(gw.app) as client:
            res = client.get("/api/connect", headers={"Authorization": "Bearer reader"})
            assert res.status_code == 403 or "full-control-token" not in res.text, (
                "a read-scoped key retrieved the full control token from /api/connect"
            )
    finally:
        asyncio.run(router.stop())


# ---------------------------------------------------------------------------
# P0 (fix-round regression) — router box and gateway box must share one view
# ---------------------------------------------------------------------------


def test_p0_router_and_gateway_knowledge_views_do_not_drop_each_others_entries(
    tmp_path,
) -> None:
    kb_dir = tmp_path / "kb"
    gw, router = _gw(tmp_path, knowledge_dir=kb_dir)
    try:
        with TestClient(gw.app) as client:
            # The dashboard opens the gateway's KnowledgeBox cache first (empty).
            status = client.get("/api/knowledge/status", headers=AUTH).json()
            assert status["counts"]["total"] == 0

            # A turn captures a lesson through the router's KnowledgeBox.
            router_id = router._capture_knowledge(
                layer="fact",
                content="Router-captured lesson.",
                source="guide",
                task_id="task-router",
            )
            assert router_id

            # The control plane writes through its own cached KnowledgeBox.
            added = client.post(
                "/api/knowledge/add",
                headers=AUTH,
                json={"layer": "fact", "content": "API-added lesson."},
            )
            assert added.status_code == 200 and added.json()["captured"] is True

            listed = client.get("/api/knowledge/entries", headers=AUTH).json()
            assert listed["total"] == 2, listed

        fresh = KnowledgeBox(kb_dir)
        rows, total = fresh.list_entries()
        contents = {fresh.get_entry(row["id"])["entry"]["content"] for row in rows}
        assert total == 2, "a control-plane write dropped a router-captured entry"
        assert contents == {"Router-captured lesson.", "API-added lesson."}
    finally:
        asyncio.run(router.stop())


# ---------------------------------------------------------------------------
# P1 (fix-round regression) — export/import round-trip of versions and redaction
# ---------------------------------------------------------------------------


def test_p1_export_import_roundtrip_handles_updated_entries_and_redacted_imports(
    tmp_path,
) -> None:
    # A revised entry keeps its historical id (contract §10.2/§10.8); its export
    # must be importable into another store.
    source = KnowledgeBox(tmp_path / "src")
    entry = source.capture(layer="fact", content="Original lesson body.", source="manual")
    entry_id = entry.entry_id or ""
    source.update(entry_id, content="Revised lesson body.")
    source.promote(entry_id)
    doc = source.export_document()

    target = KnowledgeBox(tmp_path / "dst")
    try:
        result = target.import_manifest(doc)
    except KnowledgeBoxError as err:
        raise AssertionError(f"export of a revised entry cannot be re-imported: {err}") from err
    assert result.imported == 1
    detail = target.get_entry(entry_id)
    assert detail["entry"]["content"] == "Revised lesson body."
    assert detail["entry"]["contentHash"] == compute_content_hash("Revised lesson body.")

    # A high-PII import is stored redacted under the id of the source content;
    # exporting and re-importing it must round-trip too.
    email = "alice@example.com"
    pii_content = f"Escalate refunds to {email} for approval."
    pii_id = compute_entry_id("fact", "global", pii_content)
    red_src = KnowledgeBox(tmp_path / "red-src")
    imported = red_src.import_manifest(
        _package(_entry("fact", pii_content, review="candidate"))
    )
    assert imported.imported == 1 and imported.redacted == 1
    red_src.promote(pii_id)
    red_doc = red_src.export_document()

    red_dst = KnowledgeBox(tmp_path / "red-dst")
    try:
        red_dst.import_manifest(red_doc)
    except KnowledgeBoxError as err:
        raise AssertionError(f"redacted import cannot be re-imported: {err}") from err
    stored = red_dst.get_entry(pii_id)["entry"]["content"]
    assert email not in stored

    # Contract §10.8: re-importing changed content under the same id is a new
    # version, not a rejection.
    base = KnowledgeBox(tmp_path / "base")
    fact = base.capture(layer="fact", content="Upsert target body.", source="manual")
    fact_id = fact.entry_id or ""
    base.promote(fact_id)
    original = base.export_document()
    changed = json.loads(json.dumps(original))
    revised_body = "Upsert target body, revised."
    for row in changed["entries"]:
        if row["id"] == fact_id:
            row["content"] = revised_body
            row["contentHash"] = compute_content_hash(revised_body)
    for row in changed["manifest"]:
        if row["id"] == fact_id:
            row["contentHash"] = compute_content_hash(revised_body)
    dst = KnowledgeBox(tmp_path / "upsert-dst")
    dst.import_manifest(original)
    before_version = dst.get_entry(fact_id)["entry"]["version"]
    try:
        upserted = dst.import_manifest(changed)
    except KnowledgeBoxError as err:
        raise AssertionError(f"changed content under the same id was rejected: {err}") from err
    assert upserted.updated == 1
    after = dst.get_entry(fact_id)["entry"]
    assert after["content"] == revised_body
    assert after["version"] > before_version


# ---------------------------------------------------------------------------
# P1 (round-2 regression) — /api/knowledge/status must refresh like other reads
# ---------------------------------------------------------------------------


def test_p1_status_counts_refresh_after_external_writer(tmp_path) -> None:
    kb_dir = tmp_path / "kb"
    gw, router = _gw(tmp_path, knowledge_dir=kb_dir)
    try:
        with TestClient(gw.app) as client:
            # Open the shared gateway box on the empty store.
            opened = client.get("/api/knowledge/status", headers=AUTH).json()
            assert opened["counts"]["total"] == 0

            # A CLI/other-process writer adds an entry (separate KnowledgeBox).
            external = KnowledgeBox(kb_dir)
            captured = external.capture(
                layer="fact", content="CLI-written fact.", source="manual"
            )
            assert captured.captured

            # The status endpoint is a read: it must report the new counts, not
            # the stale cached view (contract §10.5 / test-plan B7).
            status = client.get("/api/knowledge/status", headers=AUTH).json()
            listed = client.get("/api/knowledge/entries", headers=AUTH).json()
            assert status["counts"]["total"] == 1, status["counts"]
            assert listed["total"] == 1
            assert status["byLayer"] == KnowledgeBox(kb_dir).status()["byLayer"]
    finally:
        asyncio.run(router.stop())


# ---------------------------------------------------------------------------
# P1 (round-3 regression) — import history chain must obey the capture filter
# ---------------------------------------------------------------------------


def _history_entry(entry_id: str, version: int, content: str, *, sensitivity: str = "internal") -> dict:
    return {
        "id": entry_id,
        "layer": "fact",
        "scope": "global",
        "review": "candidate",
        "version": version,
        "sensitivity": sensitivity,
        "provenance": {"source": "manual", "at": "2026-12-18T00:00:00Z"},
        "contentHash": compute_content_hash(content),
        "expiresAt": None,
        "protected": False,
        "content": content,
        "title": f"v{version}",
        "trigger": "",
        "tags": [],
        "meta": {},
        "seenCount": 1,
        "firstSeenAt": "2026-12-18T00:00:00Z",
        "lastSeenAt": "2026-12-18T00:00:00Z",
    }


def test_p1_import_history_chain_cannot_smuggle_unfiltered_content(tmp_path) -> None:
    secret = "AKIAIOSFODNN7EXAMPLE"
    secret_content = f"The AWS key is {secret} and must rotate."
    final_content = "Benign final body."
    root = tmp_path / "secret-kb"
    box = KnowledgeBox(root)
    entry_id = compute_entry_id("fact", "global", secret_content)
    history = {
        entry_id: [
            {
                "version": 1,
                "action": "capture",
                "at": "2026-12-18T00:00:00Z",
                "entry": _history_entry(entry_id, 1, secret_content),
            },
            {
                "version": 2,
                "action": "update",
                "at": "2026-12-18T00:00:00Z",
                "entry": _history_entry(entry_id, 2, final_content),
            },
        ]
    }
    payload = {
        "schemaVersion": SCHEMA_VERSION,
        "entries": [_history_entry(entry_id, 2, final_content)],
        "manifest": [
            {
                "id": entry_id,
                "layer": "fact",
                "contentHash": compute_content_hash(final_content),
                "version": 2,
            }
        ],
        "history": history,
    }
    try:
        result = box.import_manifest(payload)
    except KnowledgeBoxError:
        result = None
    on_disk = "".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in root.rglob("*")
        if p.is_file() and p.name != "index.sqlite"
    )
    assert secret not in on_disk, "critical secret imported through the history chain"
    if result is not None and result.imported:
        detail = box.get_entry(entry_id)
        assert secret not in json.dumps(detail.get("history", []))

    # Same for a history record marked private, which may never be stored.
    private_root = tmp_path / "private-kb"
    private_box = KnowledgeBox(private_root)
    private_content = "PRIVATE-HISTORY-CONTENT-9f2c"
    pid = compute_entry_id("fact", "global", private_content)
    private_payload = {
        "schemaVersion": SCHEMA_VERSION,
        "entries": [_history_entry(pid, 2, "Benign second body.")],
        "manifest": [
            {
                "id": pid,
                "layer": "fact",
                "contentHash": compute_content_hash("Benign second body."),
                "version": 2,
            }
        ],
        "history": {
            pid: [
                {
                    "version": 1,
                    "action": "capture",
                    "at": "2026-12-18T00:00:00Z",
                    "entry": _history_entry(pid, 1, private_content, sensitivity="private"),
                },
                {
                    "version": 2,
                    "action": "update",
                    "at": "2026-12-18T00:00:00Z",
                    "entry": _history_entry(pid, 2, "Benign second body."),
                },
            ]
        },
    }
    with contextlib.suppress(KnowledgeBoxError):
        private_box.import_manifest(private_payload)
    private_disk = "".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in private_root.rglob("*")
        if p.is_file() and p.name != "index.sqlite"
    )
    assert private_content not in private_disk, "private history content was stored"
