"""`outfall knowledge …` — the Knowledge Box CLI (contract §10.5).

Every verb calls the same service module as `/api/knowledge/*`
(`core/knowledge_box.py`), so the CLI and the control plane cannot disagree on
counts or rows.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import NoReturn

from outfall.core.config import ConfigManager
from outfall.core.knowledge_box import KnowledgeBox, KnowledgeBoxError
from outfall.core.secure_io import write_private

USAGE = """Usage:
  outfall knowledge list [--layer L] [--review R] [--limit N] [--offset N] [--json]
  outfall knowledge search <query> [--layer L] [--review R] [--limit N] [--json]
  outfall knowledge show <id> [--json]
  outfall knowledge add --layer L --content TEXT [--source manual|correction]
                        [--title T] [--trigger T] [--tags a,b] [--scope S]
                        [--sensitivity S] [--expires-at ISO] [--protected]
                        [--task-id ID] [--request-id ID] [--crossing-id ID] [--json]
  outfall knowledge add --layer L --file PATH [options]
  outfall knowledge import <path|->
  outfall knowledge export [--layer L] [--out PATH]
  outfall knowledge promote <id>
  outfall knowledge reject <id>
  outfall knowledge diff <id> [--from N] [--to N]
  outfall knowledge rollback <id> [--to N]
  outfall knowledge forget <id>

Layers: fact, procedure, episode, pack.
Reviews: candidate, promoted, rejected, retired.
`search` is the explicit search path and may return episodes; turn retrieval
(`KnowledgeBox.begin_turn`) never includes episodes.
"""


def _fail(msg: str) -> NoReturn:
    print(f"outfall knowledge: {msg}", file=sys.stderr)
    sys.exit(1)


def _parse_int(raw: str, name: str) -> int:
    try:
        return int(raw)
    except ValueError:
        _fail(f"{name} must be an integer")
        return 0


def _option(args: list[str], i: int, name: str) -> tuple[str | None, int]:
    a = args[i]
    if a == name and i + 1 < len(args):
        return args[i + 1], i + 2
    if a.startswith(f"{name}="):
        return a[len(name) + 1 :], i + 1
    return None, i


async def _open_box(config_path: str | None) -> KnowledgeBox:
    config = await ConfigManager.load(config_path)
    return KnowledgeBox.from_config(config)


async def main(args: list[str], config_path: str | None = None) -> None:
    if not args or args[0] in ("--help", "-h", "help"):
        print(USAGE)
        return
    verb = args[0]
    rest = args[1:]
    box = await _open_box(config_path)
    try:
        await _run_verb(box, verb, rest)
    except KnowledgeBoxError as err:
        _fail(str(err))


async def _run_verb(box: KnowledgeBox, verb: str, args: list[str]) -> None:
    if verb in ("list", "search"):
        layer: str | None = None
        review: str | None = None
        limit = 100 if verb == "list" else 20
        offset = 0
        as_json = False
        positionals: list[str] = []
        i = 0
        while i < len(args):
            value, nxt = _option(args, i, "--layer")
            if value is not None:
                layer = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--review")
            if value is not None:
                review = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--limit")
            if value is not None:
                limit = _parse_int(value, "--limit")
                i = nxt
                continue
            value, nxt = _option(args, i, "--offset")
            if value is not None:
                offset = _parse_int(value, "--offset")
                i = nxt
                continue
            if args[i] == "--json":
                as_json = True
                i += 1
                continue
            if args[i].startswith("--"):
                _fail(f"unknown option {args[i]!r}")
                return
            positionals.append(args[i])
            i += 1
        limit = max(0, min(limit, 500))
        offset = max(0, offset)
        q = " ".join(positionals) if verb == "search" else None
        if verb == "search" and not q:
            _fail("search needs a query")
        rows, total = box.search(
            q or "", layer=layer, review=review, limit=limit
        ) if verb == "search" else box.list_entries(
            layer=layer, review=review, q=None, limit=limit, offset=offset
        )
        if as_json:
            print(json.dumps({"entries": rows, "total": total}, indent=2))
            return
        if not rows:
            print("no knowledge entries")
            return
        print(f"{total} entr{'y' if total == 1 else 'ies'}")
        for row in rows:
            print(
                f"{row['id']}  {row['layer']:<9} {row['review']:<9} v{row['version']}  "
                f"{row['sensitivity']:<8} {row.get('title') or ''}".rstrip()
            )
        return

    if verb == "show":
        as_json = False
        entry_id = ""
        for a in args:
            if a == "--json":
                as_json = True
            elif not a.startswith("--") and not entry_id:
                entry_id = a
        if not entry_id:
            _fail("show needs an entry id")
        detail = box.get_entry(entry_id)
        if as_json:
            print(json.dumps(detail, indent=2))
            return
        entry = detail["entry"]
        print(f"id:          {entry['id']}")
        print(f"layer:       {entry['layer']}")
        print(f"review:      {entry['review']} (v{entry['version']})")
        print(f"scope:       {entry['scope']}")
        print(f"sensitivity: {entry['sensitivity']}")
        print(f"protected:   {entry['protected']}")
        print(f"contentHash: {entry['contentHash']}")
        print(f"provenance:  {json.dumps(detail['provenance'])}")
        print(f"untrusted:   {detail['untrusted']}")
        print("history:     " + ", ".join(
            f"v{h['version']}:{h['action']}" for h in detail.get("history", [])
        ))
        print("\n" + entry["content"])
        return

    if verb == "add":
        layer = None
        content: str | None = None
        file_path: str | None = None
        title = None
        trigger = None
        scope = "global"
        sensitivity = "internal"
        expires_at = None
        tags: list[str] | None = None
        protected = False
        source = "manual"
        task_id: str | None = None
        request_id: str | None = None
        crossing_id: str | None = None
        as_json = False
        i = 0
        while i < len(args):
            value, nxt = _option(args, i, "--task-id")
            if value is not None:
                task_id = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--request-id")
            if value is not None:
                request_id = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--crossing-id")
            if value is not None:
                crossing_id = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--source")
            if value is not None:
                if value not in ("manual", "correction"):
                    _fail("--source must be 'manual' or 'correction'")
                source = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--layer")
            if value is not None:
                layer = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--content")
            if value is not None:
                content = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--file")
            if value is not None:
                file_path = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--title")
            if value is not None:
                title = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--trigger")
            if value is not None:
                trigger = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--scope")
            if value is not None:
                scope = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--sensitivity")
            if value is not None:
                sensitivity = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--expires-at")
            if value is not None:
                expires_at = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--tags")
            if value is not None:
                tags = [t.strip() for t in value.split(",") if t.strip()]
                i = nxt
                continue
            if args[i] == "--protected":
                protected = True
                i += 1
                continue
            if args[i] == "--json":
                as_json = True
                i += 1
                continue
            _fail(f"unknown option {args[i]!r}")
            return
        if not layer:
            _fail("add needs --layer")
        if file_path:
            try:
                content = await asyncio.to_thread(
                    Path(file_path).expanduser().read_text, "utf-8"
                )
            except OSError as err:
                _fail(f"cannot read {file_path}: {err}")
        if content is None:
            _fail("add needs --content or --file")
        capture_result = box.capture(
            layer=layer,
            content=content,
            source=source,
            scope=scope,
            sensitivity=sensitivity,
            expires_at=expires_at,
            protected=protected,
            title=title,
            trigger=trigger,
            tags=tags,
            task_id=task_id,
            request_id=request_id,
            crossing_id=crossing_id,
        )
        if as_json:
            print(json.dumps(capture_result.to_dict(), indent=2))
        elif capture_result.captured:
            print(f"captured {capture_result.entry_id} ({capture_result.layer}) v{capture_result.version}")
        elif capture_result.duplicate:
            print(f"duplicate {capture_result.entry_id} (seen {capture_result.seen_count})")
        else:
            print(f"not captured: {capture_result.reason}")
        return

    if verb == "import":
        path = next((a for a in args if not a.startswith("--")), None)
        if not path:
            _fail("import needs a path (or - for stdin)")
        if path == "-":
            raw = sys.stdin.read()
        else:
            try:
                raw = await asyncio.to_thread(
                    Path(path).expanduser().read_text, encoding="utf-8"
                )
            except OSError as err:
                _fail(f"cannot read {path}: {err}")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as err:
            _fail(f"invalid JSON: {err}")
            return
        import_result = box.import_manifest(payload)
        print(
            f"imported {import_result.imported}, updated {import_result.updated}, "
            f"unchanged {import_result.unchanged} ({len(import_result.ids)} changed)"
        )
        return

    if verb == "export":
        layer = None
        out_path: str | None = None
        i = 0
        while i < len(args):
            value, nxt = _option(args, i, "--layer")
            if value is not None:
                layer = value
                i = nxt
                continue
            value, nxt = _option(args, i, "--out")
            if value is not None:
                out_path = value
                i = nxt
                continue
            _fail(f"unknown option {args[i]!r}")
            return
        text = box.export_bytes(layer=layer)
        if out_path:
            try:
                write_private(Path(out_path).expanduser(), text)
            except OSError as err:
                _fail(f"cannot write {out_path}: {err}")
            print(f"exported to {out_path}")
        else:
            sys.stdout.write(text)
        return

    if verb in ("promote", "reject", "forget"):
        action_id = next((a for a in args if not a.startswith("--")), None)
        if not action_id:
            _fail(f"{verb} needs an entry id")
        if verb == "promote":
            entry = box.promote(action_id)
            print(f"promoted {entry.id} v{entry.version}")
        elif verb == "reject":
            entry = box.reject(action_id)
            print(f"rejected {entry.id} v{entry.version}")
        else:
            tomb = box.forget(action_id)
            print(f"forgotten {tomb.id} at {tomb.forgotten_at}")
        return

    if verb == "rollback":
        entry_id = ""
        to_version: int | None = None
        i = 0
        while i < len(args):
            value, nxt = _option(args, i, "--to")
            if value is not None:
                to_version = _parse_int(value, "--to")
                i = nxt
                continue
            if args[i].startswith("--"):
                _fail(f"unknown option {args[i]!r}")
                return
            if not entry_id:
                entry_id = args[i]
            i += 1
        if not entry_id:
            _fail("rollback needs an entry id")
        entry = box.rollback(entry_id, to_version=to_version)
        print(f"rolled back {entry.id} -> v{entry.version}")
        return

    if verb == "diff":
        entry_id = ""
        from_version: int | None = None
        to_version = None
        i = 0
        while i < len(args):
            value, nxt = _option(args, i, "--from")
            if value is not None:
                from_version = _parse_int(value, "--from")
                i = nxt
                continue
            value, nxt = _option(args, i, "--to")
            if value is not None:
                to_version = _parse_int(value, "--to")
                i = nxt
                continue
            if args[i].startswith("--"):
                _fail(f"unknown option {args[i]!r}")
                return
            if not entry_id:
                entry_id = args[i]
            i += 1
        if not entry_id:
            _fail("diff needs an entry id")
        sys.stdout.write(box.diff(entry_id, from_version=from_version, to_version=to_version))
        return

    _fail(f"unknown verb {verb!r}\n\n{USAGE}")


__all__ = ["USAGE", "main"]
