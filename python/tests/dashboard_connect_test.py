"""Static dashboard checks for the "Connect a harness" panel (FE-H1).

The dashboard is a build-free vanilla SPA, so these tests pin the served shell,
the JS hooks/state handling and the asset serving contract rather than a JS
runtime. They are hermetic: no network, no daemon, no browser.
"""

from __future__ import annotations

import json

import httpx

from outfall.core.router import Outfall, RouterDeps
from outfall.gateway.gateway import LlmGateway

from .helpers import FakeLocal


def _cfg_path(tmp_path, extra: dict | None = None) -> str:
    config = {
        "privacy": {"enabled": True, "mode": "rewrite", "blockOnCritical": True},
        **(extra or {}),
    }
    p = str(tmp_path / "config.json")
    with open(p, "w") as f:
        json.dump(config, f)
    return p


async def _start(tmp_path, *, cfg=None, local=None, auth_token=None, read_only=False):
    path = cfg or _cfg_path(tmp_path)
    router = await Outfall.init(path, RouterDeps(local=local, remotes=[]))
    gw = LlmGateway(router, port=0, auth_token=auth_token, read_only=read_only)
    port = await gw.start()
    return gw, router, f"http://127.0.0.1:{port}"


async def test_dashboard_connect_panel_hooks_and_labels(tmp_path) -> None:
    token = "connect-test-token-not-in-html"
    gw, router, base = await _start(tmp_path, local=FakeLocal(["x"]), auth_token=token)
    try:
        async with httpx.AsyncClient() as client:
            res = await client.get(f"{base}/dashboard")
            js = (await client.get(f"{base}/dashboard/app.js")).text
        assert res.status_code == 200
        html = res.text
        # Panel + every state container the JS toggles.
        for hook in (
            'id="connect-block"',
            "Connect a harness",
            'id="connect-loading"',
            'id="connect-error"',
            'id="connect-error-msg"',
            'id="connect-retry"',
            'id="connect-empty"',
            'id="connect-content"',
            'id="connect-readonly"',
            'id="connect-openai-url"',
            'id="connect-anthropic-url"',
            'id="connect-auth-note"',
            'id="connect-models"',
            'id="connect-tabs"',
            'id="connect-snippet-panel"',
            'id="connect-snippet"',
            'id="connect-copy"',
            'id="connect-copy-status"',
            'id="connect-matrix-link"',
        ):
            assert hook in html
        for tab in ("chat", "responses", "anthropic", "curlsdk"):
            assert f'data-connect-tab="{tab}"' in html
        # Base-URL-first copy: auth note, scopes and honest matrix labels.
        assert "OpenAI base URL" in html
        assert "Anthropic base URL" in html
        assert "Authorization: Bearer &lt;gateway-key&gt;" in html
        assert "x-api-key" in html
        assert "--llm-key" in html and "/v1/*" in html
        assert "Certified" in html and "Recipe" in html and "Gap" in html
        assert "HARNESS-ARCHITECTURE.md" in html and "§6" in html
        assert "Pi is optional" in html
        assert "pi required" not in html.lower()
        # A literal gateway token must never be embedded in the public shell or
        # the static script.
        assert token not in html
        assert token not in js
        assert "http://127.0.0.1:8787" not in html
        assert "http://127.0.0.1:8787" not in js
    finally:
        await gw.close()


async def test_connect_script_uses_endpoint_auth_and_states(tmp_path) -> None:
    gw, router, base = await _start(tmp_path, local=FakeLocal(["x"]), auth_token="t")
    try:
        async with httpx.AsyncClient() as client:
            js = (await client.get(f"{base}/dashboard/app.js")).text
            html = (await client.get(f"{base}/dashboard")).text
        assert "/api/connect" in js
        # Data comes from the authenticated api() helper (Authorization header),
        # never from a query token or a hardcoded host.
        assert "api(\"/api/connect\")" in js
        assert 'headers["Authorization"] = "Bearer " + state.token' in js
        assert "function connectBaseUrls" in js
        assert "function connectSnippets" in js
        for needle in (
            "connect-loading",
            "connect-error",
            "connect-empty",
            "connect-readonly",
            "connect-snippet",
            "connect-copy-status",
            "readOnly",
            "navigator.clipboard",
            "<gateway-key>",
            "chat/completions",
            "/responses",
            "/v1/messages",
            "OPENAI_BASE_URL",
            "ANTHROPIC_BASE_URL",
        ):
            assert needle in js
        # The snippets use the model id `router` and placeholder key, not a
        # captured token field from /api/connect.
        assert '"model":"router"' in js
        assert "out.apiKey" not in js
        assert "connect-readonly" in html
        assert "Read-only gateway" in html
        assert 'id="connect-error"' in html and 'role="alert"' in html
        assert 'id="connect-empty"' in html
        assert 'id="connect-loading"' in html
        assert 'aria-selected="true"' in html
    finally:
        await gw.close()


async def test_connect_panel_has_no_token_input_or_write_control(tmp_path) -> None:
    """The panel is informational: copy/retry buttons only, no secrets, no writes."""
    gw, router, base = await _start(tmp_path, local=FakeLocal(["x"]), auth_token="t")
    try:
        async with httpx.AsyncClient() as client:
            html = (await client.get(f"{base}/dashboard")).text
        start = html.index('id="connect-block"')
        end = html.index("</section>", start)
        block = html[start:end]
        assert "<form" not in block.lower()
        assert "<input" not in block.lower()
        assert 'type="password"' not in block.lower()
        assert "Read-only gateway" in block
        assert "Copy connection snippet" in block
    finally:
        await gw.close()


async def test_read_only_gateway_assets_serve_without_a_build_step(tmp_path) -> None:
    gw, router, base = await _start(
        tmp_path, local=FakeLocal(["x"]), auth_token="ro-token", read_only=True
    )
    try:
        async with httpx.AsyncClient() as client:
            # /api/connect and /api/status stay auth-gated; the shell is public.
            assert (await client.get(f"{base}/api/connect")).status_code == 401
            status = await client.get(
                f"{base}/api/connect", headers={"authorization": "Bearer ro-token"}
            )
            assert status.status_code == 200
            snap = await client.get(
                f"{base}/api/status", headers={"authorization": "Bearer ro-token"}
            )
            assert snap.status_code == 200
            assert snap.json()["readOnly"] is True
            page = await client.get(f"{base}/dashboard")
            js = await client.get(f"{base}/dashboard/app.js")
            css = await client.get(f"{base}/dashboard/styles.css")
        assert page.status_code == 200
        assert js.status_code == 200 and "javascript" in js.headers.get("content-type", "")
        assert css.status_code == 200 and "text/css" in css.headers.get("content-type", "")
        html = page.text
        # Relative asset paths would break at /dashboard; cache-busting stamps
        # prove the static files are edited/served in place with no build step.
        assert "/dashboard/app.js?v=" in html
        assert "/dashboard/styles.css?v=" in html
        assert "renderConnectReadOnly" in js.text
        assert ".connect-tabs" in css.text
        assert ".connect-snippet" in css.text
        assert ".cmodel" in css.text
    finally:
        await gw.close()
