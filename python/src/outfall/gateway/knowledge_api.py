"""`/api/knowledge/*` — the Knowledge Box control plane (contract §10.5).

Auth and scopes are enforced by the gateway middleware like every other
`/api/*` route. Writes are refused with 403 on a read-only gateway; rollback and
forget additionally require `x-confirm-danger: true` (409 otherwise). Every
handler calls the one service module (`core/knowledge_box.py`), the same one
the CLI uses.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

from outfall.contracts.knowledge import LAYERS, REVIEWS
from outfall.core.knowledge_box import KnowledgeBox, KnowledgeBoxError
from outfall.gateway.openai import parse_private
from outfall.gateway.util import oai_error


def knowledge_box_for(gw: Any) -> KnowledgeBox:
    """The gateway and router share ONE Knowledge Box view for this config."""
    router = getattr(gw, "router", None)
    read_only = bool(getattr(gw, "read_only", False))
    if router is not None and hasattr(router, "knowledge_read_only"):
        router.knowledge_read_only = read_only
    shared_getter = getattr(router, "knowledge_box", None)
    if callable(shared_getter):
        shared = shared_getter()
        if isinstance(shared, KnowledgeBox):
            return shared
    cfg = gw.router.config
    kcfg = getattr(cfg, "knowledge", None)
    key = (
        str(getattr(kcfg, "dir", "")),
        bool(getattr(kcfg, "enabled", True)),
        float(getattr(kcfg, "share", 0.10)),
        int(getattr(kcfg, "max_entries", 8)),
        bool(getattr(kcfg, "auto_promote", False)),
        bool(getattr(kcfg, "capture", True)),
        read_only,
    )
    cached = getattr(gw, "_knowledge_box_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == key:
        box = cached[1]
        assert isinstance(box, KnowledgeBox)
        return box
    sink = getattr(gw.router, "_emit_event", None)
    box = KnowledgeBox.from_config(
        cfg,
        emit=sink if callable(sink) else None,
        read_only=read_only,
    )
    gw._knowledge_box_cache = (key, box)
    return box


def _read_only(gw: Any) -> JSONResponse | None:
    if gw.read_only:
        return JSONResponse(
            oai_error(403, "Knowledge Box is read-only on this gateway", "read_only_error"),
            status_code=403,
        )
    return None


def _danger_required(request: Request, action: str) -> JSONResponse | None:
    if request.headers.get("x-confirm-danger") != "true":
        return JSONResponse(
            oai_error(
                409,
                f"{action} requires x-confirm-danger: true",
                "danger_zone_required",
            ),
            status_code=409,
        )
    return None


def _error(err: KnowledgeBoxError) -> JSONResponse:
    status = int(getattr(err, "status", 500))
    code = str(getattr(err, "code", "knowledge_error"))
    error_type = "invalid_request_error" if status < 500 else "server_error"
    return JSONResponse(oai_error(status, str(err), error_type, code=code), status_code=status)


async def _json_body(request: Request) -> dict[str, Any] | None:
    raw = await request.body()
    if not raw.strip():
        return {}
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return body if isinstance(body, dict) else None


def _int_param(request: Request, name: str, default: int, *, minimum: int = 0, maximum: int = 1000) -> int:
    try:
        value = int(request.query_params.get(name, str(default)))
    except ValueError:
        return default
    return max(minimum, min(value, maximum))


async def handle_knowledge_status(gw: Any) -> Any:
    try:
        data = knowledge_box_for(gw).status()
    except KnowledgeBoxError as err:
        return _error(err)
    data["gatewayReadOnly"] = bool(gw.read_only)
    return JSONResponse(data)


async def handle_knowledge_list(gw: Any, request: Request) -> Any:
    params = request.query_params
    layer = params.get("layer") or None
    review = params.get("review") or None
    q = params.get("q") or None
    limit = _int_param(request, "limit", 100, maximum=500)
    offset = _int_param(request, "offset", 0, maximum=100_000)
    try:
        rows, total = knowledge_box_for(gw).list_entries(
            layer=layer, review=review, q=q, limit=limit, offset=offset
        )
    except KnowledgeBoxError as err:
        return _error(err)
    return JSONResponse(
        {
            "entries": rows,
            "total": total,
            "limit": limit,
            "offset": offset,
            "layers": list(LAYERS),
            "reviews": list(REVIEWS),
        }
    )


async def handle_knowledge_get(gw: Any, entry_id: str) -> Any:
    try:
        return JSONResponse(knowledge_box_for(gw).get_entry(entry_id))
    except KnowledgeBoxError as err:
        return _error(err)


async def _transition(gw: Any, entry_id: str, action: str) -> Any:
    ro = _read_only(gw)
    if ro:
        return ro
    box = knowledge_box_for(gw)
    try:
        if action == "promote":
            box.promote(entry_id)
        else:
            box.reject(entry_id)
        return JSONResponse({"ok": True, **box.get_entry(entry_id)})
    except KnowledgeBoxError as err:
        return _error(err)


async def handle_knowledge_promote(gw: Any, request: Request, entry_id: str) -> Any:
    return await _transition(gw, entry_id, "promote")


async def handle_knowledge_reject(gw: Any, request: Request, entry_id: str) -> Any:
    return await _transition(gw, entry_id, "reject")


async def handle_knowledge_rollback(gw: Any, request: Request, entry_id: str) -> Any:
    ro = _read_only(gw)
    if ro:
        return ro
    danger = _danger_required(request, "rollback")
    if danger:
        return danger
    body = await _json_body(request)
    if body is None:
        return JSONResponse(oai_error(400, "invalid request body"), status_code=400)
    to_version = body.get("version")
    if to_version is not None and (
        isinstance(to_version, bool) or not isinstance(to_version, int) or to_version < 1
    ):
        return JSONResponse(
            oai_error(400, "version must be an integer >= 1", param="version"), status_code=400
        )
    box = knowledge_box_for(gw)
    try:
        box.rollback(entry_id, to_version=to_version)
        return JSONResponse({"ok": True, **box.get_entry(entry_id)})
    except KnowledgeBoxError as err:
        return _error(err)


async def handle_knowledge_forget(gw: Any, request: Request, entry_id: str) -> Any:
    ro = _read_only(gw)
    if ro:
        return ro
    danger = _danger_required(request, "forget")
    if danger:
        return danger
    try:
        tomb = knowledge_box_for(gw).forget(entry_id)
        return JSONResponse(
            {
                "ok": True,
                "entryId": tomb.id,
                "forgottenAt": tomb.forgotten_at,
            }
        )
    except KnowledgeBoxError as err:
        return _error(err)


async def handle_knowledge_add(gw: Any, request: Request) -> Any:
    ro = _read_only(gw)
    if ro:
        return ro
    body = await _json_body(request)
    if body is None:
        return JSONResponse(oai_error(400, "invalid request body"), status_code=400)
    private_marker, private_err = parse_private(body, request)
    if private_err:
        return JSONResponse(
            oai_error(400, f"Invalid request body: {private_err}", param="outfall"),
            status_code=400,
        )
    layer = body.get("layer")
    content = body.get("content")
    if not isinstance(layer, str) or layer not in LAYERS:
        return JSONResponse(
            oai_error(400, f"layer must be one of {', '.join(LAYERS)}", param="layer"),
            status_code=400,
        )
    if not isinstance(content, str):
        return JSONResponse(
            oai_error(400, "content must be a string", param="content"), status_code=400
        )
    tags = body.get("tags")
    if tags is not None and (
        not isinstance(tags, list) or any(not isinstance(t, str) for t in tags)
    ):
        return JSONResponse(oai_error(400, "tags must be an array of strings", param="tags"), status_code=400)
    if "protected" in body and not isinstance(body["protected"], bool):
        return JSONResponse(
            oai_error(400, "protected must be a boolean", param="protected"), status_code=400
        )
    protected = bool(body.get("protected", False))
    source_raw = body.get("source", "manual")
    if not isinstance(source_raw, str) or source_raw not in ("manual", "correction"):
        return JSONResponse(
            oai_error(400, "source must be 'manual' or 'correction'", param="source"),
            status_code=400,
        )
    source = source_raw
    raw_cross_header = request.headers.get("x-outfall-raw-crossing")
    raw_crossing = False
    if raw_cross_header is not None:
        raw_value = raw_cross_header.strip().lower()
        if raw_value not in ("true", "false", "1", "0"):
            return JSONResponse(
                oai_error(
                    400,
                    "x-outfall-raw-crossing must be true or false",
                    param="x-outfall-raw-crossing",
                ),
                status_code=400,
            )
        raw_crossing = raw_value in ("true", "1")
    body_raw_crossing = body.get("rawCrossing", body.get("raw_crossing"))
    if body_raw_crossing is not None:
        if not isinstance(body_raw_crossing, bool):
            return JSONResponse(
                oai_error(400, "rawCrossing must be a boolean", param="rawCrossing"),
                status_code=400,
            )
        raw_crossing = raw_crossing or body_raw_crossing
    model_raw = body.get("model")
    model = model_raw if isinstance(model_raw, str) else None
    if model:
        normalised_model = model.strip().lower()
        local_model = getattr(getattr(gw.router, "local", None), "model_id", "") or ""
        if normalised_model == "local" or (
            isinstance(local_model, str) and local_model and normalised_model == local_model.lower()
        ):
            model = "local"
    effective_private = bool(private_marker or getattr(gw.router, "default_private", False))
    scope_raw = body.get("scope")
    scope = scope_raw if isinstance(scope_raw, str) else "global"
    sensitivity_raw = body.get("sensitivity")
    sensitivity = sensitivity_raw if isinstance(sensitivity_raw, str) else "internal"
    expires_raw = body.get("expiresAt")
    expires_at = expires_raw if isinstance(expires_raw, str) else None
    title_raw = body.get("title")
    title = title_raw if isinstance(title_raw, str) else None
    trigger_raw = body.get("trigger")
    trigger = trigger_raw if isinstance(trigger_raw, str) else None
    task_raw = body.get("taskId")
    task_id = task_raw if isinstance(task_raw, str) else None
    request_raw = body.get("requestId")
    request_id = request_raw if isinstance(request_raw, str) else None
    crossing_raw = body.get("crossingId")
    crossing_id = crossing_raw if isinstance(crossing_raw, str) else None
    try:
        result = knowledge_box_for(gw).capture(
            layer=layer,
            content=content,
            source=source,
            scope=scope,
            sensitivity=sensitivity,
            expires_at=expires_at,
            protected=protected,
            private=effective_private,
            model=model,
            raw_crossing=raw_crossing,
            title=title,
            trigger=trigger,
            tags=tags,
            task_id=task_id,
            request_id=request_id,
            crossing_id=crossing_id,
        )
    except KnowledgeBoxError as err:
        return _error(err)
    return JSONResponse({"ok": True, **result.to_dict()})


async def handle_knowledge_import(gw: Any, request: Request) -> Any:
    ro = _read_only(gw)
    if ro:
        return ro
    raw = await request.body()
    try:
        payload = json.loads(raw) if raw.strip() else None
    except json.JSONDecodeError:
        return JSONResponse(oai_error(400, "invalid request body"), status_code=400)
    try:
        result = knowledge_box_for(gw).import_manifest(payload)
    except KnowledgeBoxError as err:
        return _error(err)
    return JSONResponse({"ok": True, **result.to_dict()})


async def handle_knowledge_export(gw: Any, request: Request) -> Any:
    layer = request.query_params.get("layer") or None
    try:
        text = knowledge_box_for(gw).export_bytes(layer=layer)
    except KnowledgeBoxError as err:
        return _error(err)
    return Response(content=text, media_type="application/json")


__all__ = [
    "handle_knowledge_add",
    "handle_knowledge_export",
    "handle_knowledge_forget",
    "handle_knowledge_get",
    "handle_knowledge_import",
    "handle_knowledge_list",
    "handle_knowledge_promote",
    "handle_knowledge_reject",
    "handle_knowledge_rollback",
    "handle_knowledge_status",
    "knowledge_box_for",
]
