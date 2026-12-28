"""Knowledge Box schema — one envelope for every layer (contract §10.2).

Pure models and pure content helpers: no I/O, no network. The store
(`core/knowledge_box.py`) owns all file access; the API and CLI call that one
service module so their counts and entries cannot disagree.

Entry ids are deterministic over layer + scope + normalised content for a new
capture. Existing entries keep their id across later versions (promotion,
re-import with changed content, rollback) because history is keyed by id and
rollback writes a new, higher version rather than replacing the entry.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = 1
INDEX_SCHEMA_VERSION = 1
MAX_CONTENT_BYTES = 8192

Layer = Literal["fact", "procedure", "episode", "pack"]
Review = Literal["candidate", "promoted", "rejected", "retired"]
Sensitivity = Literal["public", "internal", "private"]
ProvenanceSource = Literal[
    "decision", "request_log", "guide", "handback", "correction", "manual", "import"
]

LAYERS: tuple[str, ...] = ("fact", "procedure", "episode", "pack")
REVIEWS: tuple[str, ...] = ("candidate", "promoted", "rejected", "retired")
SENSITIVITIES: tuple[str, ...] = ("public", "internal", "private")
PROVENANCE_SOURCES: tuple[str, ...] = (
    "decision",
    "request_log",
    "guide",
    "handback",
    "correction",
    "manual",
    "import",
)

_ID_RE = re.compile(r"^kb_[0-9a-f]{16}$")
_PROJECT_SCOPE_RE = re.compile(r"^project:[A-Za-z0-9_.-]+$")


def normalize_content(text: str) -> str:
    """The one normal form used for ids and content hashes."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    lines = [line.rstrip() for line in lines]
    return "\n".join(lines).strip()


def compute_content_hash(text: str) -> str:
    """SHA-256 over the normalised content."""
    return hashlib.sha256(normalize_content(text).encode("utf-8")).hexdigest()


def entry_id_for_content_hash(layer: str, scope: str, content_hash: str) -> str:
    """Deterministic id from layer + scope + already-normalised content hash.

    Deriving the id through the content hash keeps the id deterministic over
    layer + scope + normalised content while letting a redacted import prove
    its historical id without retaining the raw (secret/PII) content.
    """
    key = f"{layer}\x00{scope}\x00{content_hash}"
    return "kb_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def compute_entry_id(layer: str, scope: str, content: str) -> str:
    """Deterministic `kb_<sha256[..16]>` over layer + scope + normalised content."""
    return entry_id_for_content_hash(layer, scope, compute_content_hash(content))


def migrate_manifest(raw: dict[str, Any]) -> dict[str, Any]:
    """Pure schema migration for the store manifest.

    v1 is the first shipped schema; an older manifest (missing schemaVersion)
    migrates by stamping 1 and dropping stale index metadata so the derived
    index is rebuilt from source. A newer schema is refused by the caller
    before this runs.
    """
    version = raw.get("schemaVersion", 0)
    if not isinstance(version, int) or isinstance(version, bool):
        raise ValueError("manifest schemaVersion must be an integer")
    if version > SCHEMA_VERSION:
        raise ValueError(
            f"store schemaVersion {version} is newer than this binary supports ({SCHEMA_VERSION})"
        )
    out = dict(raw)
    if version < SCHEMA_VERSION:
        out["schemaVersion"] = SCHEMA_VERSION
        out.pop("index", None)
    return out


class Provenance(BaseModel):
    """Where a lesson came from — ids only, never turn text."""

    source: ProvenanceSource
    task_id: str | None = Field(default=None, alias="taskId")
    request_id: str | None = Field(default=None, alias="requestId")
    crossing_id: str | None = Field(default=None, alias="crossingId")
    turn_index: int | None = Field(default=None, alias="turnIndex")
    at: str

    model_config = {"populate_by_name": True, "extra": "ignore", "validate_assignment": True}


class KnowledgeEntry(BaseModel):
    """The envelope every Knowledge Box layer shares (contract §10.2)."""

    id: str
    layer: Layer
    scope: str = "global"
    review: Review = "candidate"
    version: int = Field(default=1, ge=1)
    sensitivity: Sensitivity = "internal"
    provenance: Provenance
    content_hash: str = Field(alias="contentHash")
    expires_at: str | None = Field(default=None, alias="expiresAt")
    protected: bool = False
    content: str
    # Additive metadata: title/trigger are used for progressive disclosure and
    # procedure matching; meta carries layer-specific extras (slug, untrusted…).
    title: str | None = None
    trigger: str | None = None
    tags: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)
    seen_count: int = Field(default=1, alias="seenCount")
    first_seen_at: str | None = Field(default=None, alias="firstSeenAt")
    last_seen_at: str | None = Field(default=None, alias="lastSeenAt")

    model_config = {"populate_by_name": True, "extra": "ignore", "validate_assignment": True}

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID_RE.match(value):
            raise ValueError(f"id {value!r} must match kb_<sha256[..16]>")
        return value

    @field_validator("scope")
    @classmethod
    def _check_scope(cls, value: str) -> str:
        if value == "global" or _PROJECT_SCOPE_RE.match(value):
            return value
        raise ValueError("scope must be 'global' or 'project:<projectHash>'")


class Tombstone(BaseModel):
    """What remains after `forget`: id + forgottenAt only (contract §10.4)."""

    id: str
    forgotten_at: str = Field(alias="forgottenAt")

    model_config = {"populate_by_name": True, "extra": "ignore", "validate_assignment": True}


class KnowledgeHistoryRecord(BaseModel):
    """One append-only line in `history/<id>.jsonl`."""

    version: int
    action: str
    at: str
    entry: KnowledgeEntry

    model_config = {"populate_by_name": True, "extra": "ignore", "validate_assignment": True}


class IndexState(BaseModel):
    schema_version: int = Field(alias="schemaVersion")
    source_hash: str = Field(default="", alias="sourceHash")
    built_at: str = Field(default="", alias="builtAt")
    fts: bool = False

    model_config = {"populate_by_name": True, "extra": "ignore", "validate_assignment": True}


class StoreManifest(BaseModel):
    """The store's root manifest; carries the schemaVersion guard."""

    schema_version: int = Field(default=SCHEMA_VERSION, alias="schemaVersion")
    index: IndexState | None = None

    model_config = {"populate_by_name": True, "extra": "allow", "validate_assignment": True}


__all__ = [
    "INDEX_SCHEMA_VERSION",
    "LAYERS",
    "MAX_CONTENT_BYTES",
    "PROVENANCE_SOURCES",
    "REVIEWS",
    "SCHEMA_VERSION",
    "SENSITIVITIES",
    "IndexState",
    "KnowledgeEntry",
    "KnowledgeHistoryRecord",
    "Layer",
    "Provenance",
    "ProvenanceSource",
    "Review",
    "Sensitivity",
    "StoreManifest",
    "Tombstone",
    "compute_content_hash",
    "compute_entry_id",
    "entry_id_for_content_hash",
    "migrate_manifest",
    "normalize_content",
]
