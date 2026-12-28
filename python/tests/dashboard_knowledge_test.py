"""Static dashboard checks for the Knowledge Box view and settings (FE-KB1/FE-KB2).

The SPA has no build step or JS test runner, so these tests pin the served HTML
hooks, the JS endpoint/state wiring and the API surface the view reads. They are
hermetic: no network, no daemon, no browser.
"""

from __future__ import annotations

import json

import httpx

from outfall.core.router import Outfall, RouterDeps
from outfall.gateway.gateway import LlmGateway

from .helpers import FakeLocal


def _cfg_path(tmp_path) -> str:
    config = {
        "privacy": {"enabled": True, "mode": "redact"},
        "knowledge": {
            "enabled": True,
            "dir": str(tmp_path / "kb"),
            "share": 0.10,
            "maxEntries": 8,
            "autoPromote": False,
            "capture": True,
        },
    }
    p = tmp_path / "config.json"
    p.write_text(json.dumps(config), encoding="utf-8")
    return str(p)


async def _start(tmp_path, *, auth_token=None, read_only=False):
    path = _cfg_path(tmp_path)
    router = await Outfall.init(path, RouterDeps(local=FakeLocal(["x"]), remotes=[]))
    gw = LlmGateway(router, port=0, auth_token=auth_token, read_only=read_only)
    port = await gw.start()
    return gw, router, f"http://127.0.0.1:{port}"


async def test_dashboard_knowledge_tab_and_panel_hooks(tmp_path) -> None:
    token = "kb-dashboard-token-not-in-html"
    gw, router, base = await _start(tmp_path, auth_token=token)
    try:
        async with httpx.AsyncClient() as client:
            page = await client.get(f"{base}/dashboard")
            js = (await client.get(f"{base}/dashboard/app.js")).text
            css = (await client.get(f"{base}/dashboard/styles.css")).text
        assert page.status_code == 200
        html = page.text
        assert 'data-tab="knowledge"' in html
        assert 'data-label="Knowledge"' in html
        assert 'id="tab-knowledge"' in html
        for hook in (
            'id="kb-readonly"',
            'id="kb-loading"',
            'id="kb-error"',
            'id="kb-content"',
            'id="kb-store"',
            'id="kb-status-cards"',
            'id="kb-status-kv"',
            'id="kb-status-empty"',
            'id="kb-entries"',
            'id="kb-layers"',
            'id="kb-toolbar"',
            'id="kb-q"',
            'id="kb-review"',
            'id="kb-list-error"',
            'id="kb-list-loading"',
            'id="kb-rows"',
            'id="kb-empty"',
            'id="kb-page"',
            'id="kb-adapters"',
            'id="kb-detail"',
            'id="kb-detail-empty"',
            'id="kb-detail-loading"',
            'id="kb-detail-error"',
            'id="kb-detail-action-err"',
            'id="kb-detail-body"',
            'id="kb-settings"',
            'id="kb-store-path"',
            'id="kb-set-enabled"',
            'id="kb-set-capture"',
            'id="kb-set-autopromote"',
            'id="kb-set-share"',
            'id="kb-set-maxentries"',
            'id="kb-settings-save"',
            'id="kb-settings-err"',
            'id="kb-add-layer"',
            'id="kb-add-content"',
            'id="kb-add-btn"',
            'id="kb-add-err"',
            'id="kb-import-json"',
            'id="kb-import-btn"',
            'id="kb-import-err"',
        ):
            assert hook in html, hook
        for view in ("inbox", "fact", "procedure", "episode", "pack", "adapters"):
            assert f'data-kb-view="{view}"' in html
        # The Adapters tab is an honest read-only later-work placeholder.
        assert "Adapters — later work" in html
        assert "No adapter training in 0.3.2" in html
        # Settings explain local defaults and do not offer embeddings in 0.3.2.
        assert "no embeddings opt-in in 0.3.2" in html
        assert "Auto-promote" in html and "Default off" in html
        assert "max=\"0.20\"" in html
        assert "Songe" not in html and "Songe" not in js
        # No literal token in the public shell or static script.
        assert token not in html
        assert token not in js
        assert "/dashboard/app.js?v=" in html
        assert "/dashboard/styles.css?v=" in html
        assert ".kb-tabs" in css
        assert ".kb-badge" in css
        assert ".kb-detail-grid" in css
        assert ".kb-readonly" in css
    finally:
        await gw.close()


async def test_knowledge_script_endpoints_actions_and_danger(tmp_path) -> None:
    gw, router, base = await _start(tmp_path, auth_token="token-kb-js")
    try:
        async with httpx.AsyncClient() as client:
            js = (await client.get(f"{base}/dashboard/app.js")).text
        for needle in (
            "/api/knowledge/status",
            "/api/knowledge/entries?",
            "/api/knowledge/entries/${encodeURIComponent(id)}",
            "/api/knowledge/add",
            "/api/knowledge/import",
            "/api/config",
            "x-confirm-danger",
            "confirm(",
            "/promote",
            "/reject",
            "/rollback",
            "/forget",
            "data-kb-action",
            "data-kb-diff-version",
            "encodeURIComponent(id)",
            "kb-loading",
            "kb-error",
            "kb-empty",
            "kb-readonly",
            "kb-detail-loading",
            "kb-detail-error",
            "kb-list-loading",
            "kb-list-error",
            "kb-settings-err",
            "kb-add-err",
            "kb-import-err",
            "gatewayReadOnly",
            "data-kb-write",
            "indexRebuilt",
            "byLayer",
            "byReview",
            "storePath",
            "protected",
            "expiresAt",
            "contentHash",
            "provenance",
            "history",
            "renderKnowledgeReadOnly",
        ):
            assert needle in js, needle
        assert 'headers["Authorization"] = "Bearer " + state.token' in js
        assert "out.apiKey" not in js
        assert "navigator.clipboard" in js  # unchanged connect panel
    finally:
        await gw.close()


async def test_knowledge_api_surface_matches_dashboard_hooks(tmp_path) -> None:
    token = "kb-api-token"
    auth = {"Authorization": f"Bearer {token}"}
    gw, router, base = await _start(tmp_path, auth_token=token)
    try:
        async with httpx.AsyncClient() as client:
            added = await client.post(
                f"{base}/api/knowledge/add",
                headers=auth,
                json={"layer": "fact", "content": "Refunds over 500 need approval.", "title": "Refund rule"},
            )
            assert added.status_code == 200
            entry_id = added.json()["entryId"]
            promoted = await client.post(
                f"{base}/api/knowledge/entries/{entry_id}/promote", headers=auth, json={}
            )
            assert promoted.status_code == 200
            no_danger = await client.post(
                f"{base}/api/knowledge/entries/{entry_id}/rollback", headers=auth, json={}
            )
            assert no_danger.status_code == 409
            assert "x-confirm-danger" in no_danger.json()["error"]["message"]
            status = (await client.get(f"{base}/api/knowledge/status", headers=auth)).json()
            listed = (await client.get(f"{base}/api/knowledge/entries", headers=auth)).json()
            detail = (
                await client.get(f"{base}/api/knowledge/entries/{entry_id}", headers=auth)
            ).json()
        assert status["storePath"] == str(tmp_path / "kb")
        assert status["counts"]["total"] == 1
        assert status["counts"]["byLayer"]["fact"] == 1
        assert status["counts"]["byReview"]["promoted"] == 1
        assert isinstance(status["indexRebuilt"], bool)
        assert status["gatewayReadOnly"] is False
        assert listed["total"] == 1
        assert "content" not in listed["entries"][0]
        assert detail["entry"]["content"] == "Refunds over 500 need approval."
        assert detail["entry"]["review"] == "promoted"
        assert detail["provenance"]["source"] == "manual"
        assert detail["history"]
        assert detail["history"][-1]["version"] == 2
    finally:
        await gw.close()


async def test_knowledge_read_only_gateway_and_build_free_assets(tmp_path) -> None:
    token = "kb-readonly-token"
    auth = {"Authorization": f"Bearer {token}"}
    gw, router, base = await _start(tmp_path, auth_token=token, read_only=True)
    try:
        async with httpx.AsyncClient() as client:
            assert (await client.get(f"{base}/api/knowledge/status")).status_code == 401
            status_res = await client.get(f"{base}/api/knowledge/status", headers=auth)
            assert status_res.status_code == 200
            assert status_res.json()["gatewayReadOnly"] is True
            write = await client.post(
                f"{base}/api/knowledge/add",
                headers=auth,
                json={"layer": "fact", "content": "should not be stored"},
            )
            assert write.status_code == 403
            page = await client.get(f"{base}/dashboard")
            js = await client.get(f"{base}/dashboard/app.js")
            css = await client.get(f"{base}/dashboard/styles.css")
        assert page.status_code == 200
        assert js.status_code == 200 and "javascript" in js.headers.get("content-type", "")
        assert css.status_code == 200 and "text/css" in css.headers.get("content-type", "")
        html = page.text
        assert "Read-only gateway: browsing is available" in html
        assert "renderKnowledgeReadOnly" in js.text
        assert "disabled = ro" in js.text
        assert "x-confirm-danger" in js.text
        assert "/dashboard/app.js?v=" in html
        assert "/dashboard/styles.css?v=" in html
        assert ".kb-write-split" in css.text
    finally:
        await gw.close()
