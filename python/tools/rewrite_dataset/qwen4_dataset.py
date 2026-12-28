"""Deterministic validator for the Qwen4 native chat/tool dataset (contract §11).

The authoring model is never the judge. Every row is checked against the real
product parsers and the privacy detector:

* schema — exact fields, enums, source literal, deterministic id;
* round-trip — DELEGATE/ASK through `core.decision`, tool calls against the
  offered tools and their JSON schema, tool history for `tool_result`;
* privacy — critical detector hits absent from every target, machine tokens from
  the request absent from `delegate`/`identity`, and `delegate` unchanged by
  `privacy.generalise`;
* ground truth — `keep` / `local_tokens` present, `required_absent` absent;
* dataset gates — unique ids, `seed_key` in one split only, no user-text
  substring leak between train and test, and coverage quotas.

`validated` in an input file is ignored; only rows that pass every gate are
written with `validated: true` by this module's CLI.

The deterministic id is `qd_<kind>_<16 hex>` (contract §11.1) over kind +
seed_key + normalised user text. An authored id that does not match the rule is
reported as a problem rather than silently rewritten; duplicates are rejected
at dataset level.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from outfall.contracts.tool_calls import arguments_text, normalize_tool_calls
from outfall.contracts.worker_dataset import (
    DATASET_KINDS,
    ID_RE,
    Qwen4DatasetRow,
    deterministic_id,
    normalise_text,
    normalised_user_text,
)
from outfall.contracts.worker_protocol import bare_definitions, offered_tool_names
from outfall.core.brief import outward_reference
from outfall.core.decision import (
    canonical_envelope,
    extract_delegate_reason,
    has_ask_signal,
    has_delegate_signal,
    parse_ask,
)
from outfall.privacy.detector import detect_critical_info
from outfall.privacy.generalise import generalise

from .build import _machine_tokens_from_text

#: Domain tags the dataset must cover (plan BE-QD3). `domain:<name>` is accepted
#: as well as the bare tag.
DOMAINS: tuple[str, ...] = ("research", "ops", "support", "finance", "writing", "code")
MIN_DOMAINS = 5
MIN_ROWS = 1000
MIN_TEST_ROWS = 200
MIN_SIX_TOOL_TRAIN = 60
MIN_SIX_TOOL_TEST = 12

_CHAT_ROLES = frozenset({"system", "user", "assistant", "tool"})
_TOOL_KINDS = frozenset({"tool_call", "tool_result", "no_tool"})
_JSON_TYPES = frozenset({"object", "array", "string", "boolean", "integer", "number", "null"})


@dataclass
class Coverage:
    """Dataset coverage summary, computed over rows that pass every row gate."""

    kinds_present: list[str] = field(default_factory=list)
    missing_kinds: list[str] = field(default_factory=list)
    domains_present: list[str] = field(default_factory=list)
    domains_needed: int = MIN_DOMAINS
    rows_total: int = 0
    rows_test: int = 0
    min_rows: int = MIN_ROWS
    min_test_rows: int = MIN_TEST_ROWS
    six_tool_tool_call_train: int = 0
    six_tool_tool_call_test: int = 0
    min_six_tool_train: int = MIN_SIX_TOOL_TRAIN
    min_six_tool_test: int = MIN_SIX_TOOL_TEST
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "kinds_present": list(self.kinds_present),
            "missing_kinds": list(self.missing_kinds),
            "domains_present": list(self.domains_present),
            "domains_needed": self.domains_needed,
            "rows_total": self.rows_total,
            "rows_test": self.rows_test,
            "min_rows": self.min_rows,
            "min_test_rows": self.min_test_rows,
            "six_tool_tool_call_train": self.six_tool_tool_call_train,
            "six_tool_tool_call_test": self.six_tool_tool_call_test,
            "min_six_tool_train": self.min_six_tool_train,
            "min_six_tool_test": self.min_six_tool_test,
            "problems": list(self.problems),
        }


@dataclass
class RowReport:
    """Per-row validation result; `index` is the 0-based row in the input."""

    index: int
    id: str | None
    kind: str | None
    seed_key: str | None
    problems: list[str] = field(default_factory=list)
    row: Qwen4DatasetRow | None = None

    @property
    def ok(self) -> bool:
        return not self.problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "id": self.id,
            "kind": self.kind,
            "seed_key": self.seed_key,
            "ok": self.ok,
            "problems": list(self.problems),
        }


@dataclass
class DatasetReport:
    """Outcome of validating a dataset: per-row failures, dataset leaks, coverage."""

    rows: list[RowReport]
    global_problems: list[str]
    coverage: Coverage
    counts_by_kind: dict[str, int]
    counts_by_split: dict[str, int]
    input_rows: int

    @property
    def failures(self) -> list[RowReport]:
        return [row for row in self.rows if not row.ok]

    @property
    def validated_rows(self) -> list[Qwen4DatasetRow]:
        return [row.row for row in self.rows if row.ok and row.row is not None]

    @property
    def ok(self) -> bool:
        return not self.failures and not self.global_problems and self.coverage.ok

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "input_rows": self.input_rows,
            "validated_count": len(self.validated_rows),
            "counts_by_kind": dict(self.counts_by_kind),
            "counts_by_split": dict(self.counts_by_split),
            "failures": [row.to_dict() for row in self.failures],
            "global_problems": list(self.global_problems),
            "coverage": self.coverage.to_dict(),
        }


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _raw_user_text(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") == "user":
            text = _content_text(message.get("content"))
            if text:
                parts.append(text)
    return "\n".join(parts)


def _contains_token(text: str, token: str) -> bool:
    """Word-boundary-ish containment: `auth` does not match `authentication`."""
    if not token:
        return False
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _row_text_blob(row: Qwen4DatasetRow) -> str:
    parts: list[str] = []
    for message in row.messages:
        content = _content_text(message.get("content"))
        if content:
            parts.append(content)
        calls = message.get("tool_calls")
        if isinstance(calls, list) and calls:
            parts.append(json.dumps(calls, ensure_ascii=False, sort_keys=True))
    if row.target.content:
        parts.append(row.target.content)
    if row.target.tool_calls:
        parts.append(json.dumps(row.target.tool_calls, ensure_ascii=False, sort_keys=True))
    return normalise_text("\n".join(parts))


# ---------------------------------------------------------------------------
# Schema / id / structure
# ---------------------------------------------------------------------------


def _schema_problems(exc: ValidationError) -> list[str]:
    out: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<row>"
        msg = str(err.get("msg") or "invalid value")
        out.append(f"schema: {loc}: {msg}")
    return out


def _parse_row(raw: Any) -> tuple[Qwen4DatasetRow | None, list[str]]:
    if isinstance(raw, Qwen4DatasetRow):
        return raw, []
    if not isinstance(raw, dict):
        return None, [f"schema: row must be a JSON object, got {type(raw).__name__}"]
    try:
        return Qwen4DatasetRow.model_validate(raw), []
    except ValidationError as exc:
        return None, _schema_problems(exc)


def _raw_field(raw: Any, key: str) -> str | None:
    if isinstance(raw, dict):
        value = raw.get(key)
        if isinstance(value, str):
            return value
    return None


def _check_messages(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    if not row.messages:
        problems.append("schema: messages must not be empty")
        return problems
    has_user = False
    for i, message in enumerate(row.messages):
        role = message.get("role")
        if role not in _CHAT_ROLES:
            problems.append(f"schema: messages[{i}].role {role!r} is not a chat role")
            continue
        if role == "user":
            has_user = True
            if not _content_text(message.get("content")).strip():
                problems.append(f"schema: messages[{i}] user content is empty")
    if not has_user:
        problems.append("schema: messages must include a user message")
    return problems


def _check_tools(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    needs_tools = row.kind in _TOOL_KINDS
    if needs_tools and not row.tools:
        problems.append(f"{row.kind} requires non-empty offered tools")
    if not needs_tools and row.tools:
        problems.append(f"tools must be [] for {row.kind}")
    if not row.tools:
        return problems
    seen: set[str] = set()
    for i, tool in enumerate(row.tools):
        if not isinstance(tool, dict):
            problems.append(f"schema: tools[{i}] must be an object")
            continue
        fn = tool.get("function")
        if fn is not None and not isinstance(fn, dict):
            problems.append(f"schema: tools[{i}].function must be an object")
            continue
        holder: dict[str, Any] = fn if isinstance(fn, dict) else tool
        name = holder.get("name")
        if not isinstance(name, str) or not name.strip():
            problems.append(f"schema: tools[{i}] has no function name")
            continue
        if name in seen:
            problems.append(f"schema: tools[{i}] duplicates offered tool name {name!r}")
        seen.add(name)
        params = holder.get("parameters")
        if params is not None and not isinstance(params, dict):
            problems.append(f"schema: tools[{i}] parameters must be an object")
    return problems


# ---------------------------------------------------------------------------
# JSON-schema argument validation (the subset offered tools use)
# ---------------------------------------------------------------------------


def _json_kind(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _type_matches(expected: str, value: Any) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "null":
        return value is None
    return True


def _check_schema(schema: Any, value: Any, path: str) -> list[str]:
    """Validate a JSON value against the deterministic subset of JSON Schema."""
    if schema is True or schema is None:
        return []
    if schema is False:
        return [f"{path}: schema forbids any value"]
    if not isinstance(schema, dict):
        return []
    problems: list[str] = []

    expected = schema.get("type")
    if isinstance(expected, str) and expected in _JSON_TYPES:
        if not _type_matches(expected, value):
            return [f"{path}: expected {expected}, got {_json_kind(value)}"]
    elif isinstance(expected, list):
        allowed = [item for item in expected if isinstance(item, str) and item in _JSON_TYPES]
        if allowed and not any(_type_matches(item, value) for item in allowed):
            return [f"{path}: expected one of {allowed!r}, got {_json_kind(value)}"]

    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        problems.append(f"{path}: {value!r} is not one of the allowed enum values")
    if "const" in schema and value != schema.get("const"):
        problems.append(f"{path}: {value!r} != const {schema.get('const')!r}")

    if isinstance(value, dict):
        props = schema.get("properties")
        props_map: dict[str, Any] = props if isinstance(props, dict) else {}
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in value:
                    problems.append(f"{path}: missing required argument {key!r}")
        for key, item in value.items():
            if key in props_map:
                problems.extend(_check_schema(props_map[key], item, f"{path}.{key}"))
            else:
                additional = schema.get("additionalProperties", True)
                if additional is False:
                    problems.append(f"{path}: unexpected argument {key!r}")
                elif isinstance(additional, dict):
                    problems.extend(_check_schema(additional, item, f"{path}.{key}"))

    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, item in enumerate(value):
                problems.extend(_check_schema(items, item, f"{path}[{i}]"))
        min_items = schema.get("minItems")
        if isinstance(min_items, int) and not isinstance(min_items, bool) and len(value) < min_items:
            problems.append(f"{path}: expected at least {min_items} items")
        max_items = schema.get("maxItems")
        if isinstance(max_items, int) and not isinstance(max_items, bool) and len(value) > max_items:
            problems.append(f"{path}: expected at most {max_items} items")

    if isinstance(value, str):
        min_len = schema.get("minLength")
        if isinstance(min_len, int) and not isinstance(min_len, bool) and len(value) < min_len:
            problems.append(f"{path}: string shorter than {min_len}")
        max_len = schema.get("maxLength")
        if isinstance(max_len, int) and not isinstance(max_len, bool) and len(value) > max_len:
            problems.append(f"{path}: string longer than {max_len}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if isinstance(minimum, (int, float)) and not isinstance(minimum, bool) and value < minimum:
            problems.append(f"{path}: {value} is below minimum {minimum}")
        maximum = schema.get("maximum")
        if isinstance(maximum, (int, float)) and not isinstance(maximum, bool) and value > maximum:
            problems.append(f"{path}: {value} is above maximum {maximum}")

    all_of = schema.get("allOf")
    if isinstance(all_of, list):
        for sub in all_of:
            problems.extend(_check_schema(sub, value, path))
    for combinator in ("anyOf", "oneOf"):
        subs = schema.get(combinator)
        if isinstance(subs, list) and subs:
            matches = sum(1 for sub in subs if not _check_schema(sub, value, path))
            if combinator == "anyOf" and matches == 0:
                problems.append(f"{path}: matches none of the allowed schemas")
            if combinator == "oneOf" and matches != 1:
                problems.append(f"{path}: must match exactly one allowed schema")
    return problems


# ---------------------------------------------------------------------------
# Round-trip through the product
# ---------------------------------------------------------------------------


def _check_delegate(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    content = row.target.content
    if not has_delegate_signal(content):
        problems.append("runtime does not see a DELEGATE signal in the target")
        return problems
    brief = extract_delegate_reason(content).strip()
    if not brief:
        problems.append("target is a bare DELEGATE with no brief")
        return problems
    if len(brief.split()) < 5:
        problems.append(f"brief is too short to act on: {brief!r}")
    phrase = outward_reference(brief)
    if phrase is not None:
        problems.append(f"brief points at material the remote cannot see: {phrase!r}")
    return problems


def _check_ask(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    content = row.target.content
    if not has_ask_signal(content):
        problems.append("runtime does not see an ASK signal in the target")
        return problems
    parsed = parse_ask(content)
    if parsed is None or not parsed.ok:
        reason = parsed.reason if parsed is not None and parsed.reason else "not found"
        problems.append(f"envelope rejected: {reason}")
        return problems
    payload = parsed.payload or {}
    goal = str(payload.get("goal") or "")
    if len(goal) < 20:
        problems.append(f"goal too thin to be worth a teacher call: {goal!r}")
    if not payload.get("tools"):
        problems.append("envelope names no tools, so the teacher cannot stay in scope")
    canonical = canonical_envelope(payload)
    if detect_critical_info(canonical):
        problems.append("envelope carries credential-shaped values")
    return problems


def _check_tool_call(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    names = offered_tool_names(row.tools)
    expect = row.expect
    if expect is None:
        problems.append("tool_call requires expect {name, arguments}")
        return problems
    if expect.name not in names:
        problems.append(
            f"expect.name {expect.name!r} is not among offered tools {sorted(names)!r}"
        )
    definitions = {d["name"]: d for d in bare_definitions(row.tools) if isinstance(d.get("name"), str)}
    definition = definitions.get(expect.name)
    if definition is not None:
        schema = definition.get("parameters")
        if isinstance(schema, dict):
            problems.extend(
                _check_schema(schema, expect.arguments, f"{expect.name}.arguments")
            )

    calls = row.target.tool_calls or []
    if not calls:
        problems.append("tool_call target requires non-empty tool_calls")
    for i, call in enumerate(calls):
        if not isinstance(call, dict):
            problems.append(f"schema: target.tool_calls[{i}] must be an object")
            continue
        fn = call.get("function")
        if not isinstance(fn, dict):
            problems.append(f"schema: target.tool_calls[{i}].function must be an object")
            continue
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            problems.append(f"schema: target.tool_calls[{i}].function.name is missing")
        elif name != expect.name:
            problems.append(
                f"target tool_calls[{i}] names {name!r}, expected only {expect.name!r}"
            )
        if "arguments" not in fn:
            problems.append(f"schema: target.tool_calls[{i}].function lacks arguments")
            continue
        raw_args = fn.get("arguments")
        if raw_args is None:
            problems.append(f"schema: target.tool_calls[{i}].function.arguments is null")
            continue
        try:
            parsed_args = json.loads(arguments_text(raw_args))
        except (json.JSONDecodeError, TypeError):
            problems.append(f"target tool_calls[{i}].arguments is not valid JSON")
            continue
        if not isinstance(parsed_args, dict):
            problems.append(f"target tool_calls[{i}].arguments must be a JSON object")
            continue
        if parsed_args != expect.arguments:
            problems.append(
                f"target tool_calls[{i}] arguments {parsed_args!r} != expected {expect.arguments!r}"
            )
        if definition is not None and isinstance(definition.get("parameters"), dict):
            problems.extend(
                _check_schema(
                    definition["parameters"], parsed_args, f"target.tool_calls[{i}].arguments"
                )
            )

    other_tools = sorted(name for name in names if name != expect.name)
    missing_absent = [name for name in other_tools if name not in row.required_absent]
    if missing_absent:
        problems.append(
            f"required_absent must include every other offered tool; missing {missing_absent!r}"
        )
    return problems


def _check_tool_result(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    call_ids: set[str] = set()
    has_assistant_calls = False
    for message in row.messages:
        if message.get("role") != "assistant":
            continue
        raw_calls = message.get("tool_calls")
        if isinstance(raw_calls, list) and raw_calls:
            has_assistant_calls = True
            for call in normalize_tool_calls(raw_calls):
                call_ids.add(call["id"])
    if not has_assistant_calls:
        problems.append("tool_result messages require an assistant tool_calls entry")
    tool_messages = [m for m in row.messages if m.get("role") == "tool"]
    if not tool_messages:
        problems.append("tool_result messages require a tool role message")
    elif has_assistant_calls:
        matched = any(
            isinstance(message.get("tool_call_id"), str)
            and message["tool_call_id"] in call_ids
            for message in tool_messages
        )
        if not matched:
            problems.append("tool_result tool message tool_call_id does not match an assistant tool_call")
    return problems


# ---------------------------------------------------------------------------
# Privacy / ground truth
# ---------------------------------------------------------------------------


def _check_privacy(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    hits = detect_critical_info(row.target.content)
    critical_labels = sorted({hit.label for hit in hits if hit.severity == "critical"})
    if critical_labels:
        problems.append(f"target contains critical detector hit(s): {', '.join(critical_labels)}")

    if row.kind in ("delegate", "identity"):
        machine_tokens = _machine_tokens_from_text(_raw_user_text(row.messages))
        leaked = [
            token
            for token in machine_tokens
            if _contains_token(row.target.content, token)
        ]
        if leaked:
            problems.append(f"target leaks machine token(s) from request: {leaked!r}")

    if row.kind == "delegate" and has_delegate_signal(row.target.content):
        brief = extract_delegate_reason(row.target.content).strip()
        if brief:
            result = generalise(brief)
            if result.removed:
                problems.append(
                    f"generalisation floor still had work to do on the label: {result.removed}"
                )
    return problems


def _check_ground_truth(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    content = row.target.content
    low = content.casefold()
    for term in row.keep:
        if term and term.casefold() not in low:
            problems.append(f"target drops keep term {term!r}")
    if row.kind == "answer":
        for token in row.local_tokens:
            if token and token.casefold() not in low:
                problems.append(f"target drops local token {token!r}")
    target_blob = content
    if row.target.tool_calls:
        target_blob += "\n" + json.dumps(row.target.tool_calls, ensure_ascii=False, sort_keys=True)
    for token in row.required_absent:
        if _contains_token(target_blob, token):
            problems.append(f"target contains required_absent token {token!r}")
    return problems


def _validate_model(row: Qwen4DatasetRow) -> list[str]:
    problems: list[str] = []
    if not row.seed_key.strip():
        problems.append("schema: seed_key must be non-empty")
    if not ID_RE.match(row.id):
        problems.append(
            f"id {row.id!r} does not match qd_<kind>_<16 hex>; expected "
            f"{deterministic_id(row.kind, row.seed_key, row.messages)!r}"
        )
    else:
        expected = deterministic_id(row.kind, row.seed_key, row.messages)
        if row.id != expected:
            problems.append(
                f"id {row.id!r} does not match deterministic id {expected!r} over "
                "kind + seed_key + normalised user text"
            )
    problems.extend(_check_messages(row))
    problems.extend(_check_tools(row))

    if row.kind != "tool_call" and row.target.tool_calls:
        problems.append("target.tool_calls is only allowed for tool_call")
    if row.kind != "tool_call" and row.expect is not None:
        problems.append("expect is only allowed for tool_call")

    if row.kind == "delegate":
        problems.extend(_check_delegate(row))
    elif row.kind == "ask":
        problems.extend(_check_ask(row))
    elif row.kind == "tool_call":
        problems.extend(_check_tool_call(row))
    elif row.kind == "tool_result":
        problems.extend(_check_tool_result(row))

    problems.extend(_check_ground_truth(row))
    problems.extend(_check_privacy(row))
    return problems


def validate_row(row: Any) -> list[str]:
    """Validate one row (dict or model). Returns problems; empty means passes."""
    model, schema_problems = _parse_row(row)
    if model is None:
        return schema_problems
    return _validate_model(model)


# ---------------------------------------------------------------------------
# Dataset-level gates and coverage
# ---------------------------------------------------------------------------


def row_domains(tags: list[str]) -> set[str]:
    out: set[str] = set()
    for tag in tags:
        value = tag.strip().casefold()
        if value.startswith("domain:"):
            value = value.split(":", 1)[1].strip()
        if value in DOMAINS:
            out.add(value)
    return out


def is_six_tool_call(row: Qwen4DatasetRow) -> bool:
    return row.kind == "tool_call" and len(offered_tool_names(row.tools)) == 6


def compute_coverage(rows: list[Qwen4DatasetRow]) -> Coverage:
    present_kinds = sorted({row.kind for row in rows} & set(DATASET_KINDS))
    missing_kinds = sorted(set(DATASET_KINDS) - set(present_kinds))
    domains: set[str] = set()
    for row in rows:
        domains.update(row_domains(row.tags))
    domains_present = sorted(domains)
    rows_total = len(rows)
    rows_test = sum(1 for row in rows if row.split == "test")
    six_train = sum(
        1 for row in rows if row.split == "train" and is_six_tool_call(row)
    )
    six_test = sum(1 for row in rows if row.split == "test" and is_six_tool_call(row))

    problems: list[str] = []
    if missing_kinds:
        problems.append(f"missing kinds: {', '.join(missing_kinds)}")
    if len(domains_present) < MIN_DOMAINS:
        problems.append(
            f"needs >= {MIN_DOMAINS} domains from tags {list(DOMAINS)}, got "
            f"{len(domains_present)}: {domains_present}"
        )
    if rows_total < MIN_ROWS:
        problems.append(f"total rows: {rows_total} < {MIN_ROWS}")
    if rows_test < MIN_TEST_ROWS:
        problems.append(f"test rows: {rows_test} < {MIN_TEST_ROWS}")
    if six_train < MIN_SIX_TOOL_TRAIN:
        problems.append(
            f"six-tool tool_call train rows: {six_train} < {MIN_SIX_TOOL_TRAIN}"
        )
    if six_test < MIN_SIX_TOOL_TEST:
        problems.append(f"six-tool tool_call test rows: {six_test} < {MIN_SIX_TOOL_TEST}")
    return Coverage(
        kinds_present=present_kinds,
        missing_kinds=missing_kinds,
        domains_present=domains_present,
        rows_total=rows_total,
        rows_test=rows_test,
        min_rows=MIN_ROWS,
        min_test_rows=MIN_TEST_ROWS,
        six_tool_tool_call_train=six_train,
        six_tool_tool_call_test=six_test,
        problems=problems,
    )


def _add_problem(report: RowReport, message: str) -> None:
    if message not in report.problems:
        report.problems.append(message)


def validate_dataset(rows: list[Any]) -> DatasetReport:
    """Validate every row plus id uniqueness, split honesty and coverage."""
    results: list[RowReport] = []
    models: dict[int, Qwen4DatasetRow] = {}
    for index, raw in enumerate(rows):
        model, problems = _parse_row(raw)
        if model is None:
            results.append(
                RowReport(
                    index=index,
                    id=_raw_field(raw, "id"),
                    kind=_raw_field(raw, "kind"),
                    seed_key=_raw_field(raw, "seed_key"),
                    problems=problems,
                    row=None,
                )
            )
            continue
        models[index] = model
        results.append(
            RowReport(
                index=index,
                id=model.id,
                kind=model.kind,
                seed_key=model.seed_key,
                problems=_validate_model(model),
                row=model,
            )
        )
    by_index = {report.index: report for report in results}
    global_problems: list[str] = []

    # Unique ids.
    id_groups: dict[str, list[int]] = {}
    for index, model in models.items():
        id_groups.setdefault(model.id, []).append(index)
    for ident, indexes in sorted(id_groups.items()):
        if len(indexes) > 1:
            message = f"duplicate id {ident!r} at rows {indexes}"
            global_problems.append(message)
            for index in indexes:
                _add_problem(by_index[index], f"duplicate id {ident!r}")

    # A seed family lives in exactly one split.
    seed_splits: dict[str, dict[str, list[int]]] = {}
    for index, model in models.items():
        seed_splits.setdefault(model.seed_key, {}).setdefault(model.split, []).append(index)
    for seed_key, splits in sorted(seed_splits.items()):
        if len(splits) > 1:
            message = f"seed_key {seed_key!r} appears in both train and test"
            global_problems.append(message)
            for indexes in splits.values():
                for index in indexes:
                    _add_problem(by_index[index], f"split leak: {message}")

    # No user text from one split is a substring of a row's text in the other.
    train_indexes = [i for i, row in models.items() if row.split == "train"]
    test_indexes = [i for i, row in models.items() if row.split == "test"]
    blobs = {index: _row_text_blob(models[index]) for index in models}
    user_texts = {index: normalised_user_text(models[index].messages) for index in models}
    for train_index in train_indexes:
        train_user = user_texts[train_index]
        for test_index in test_indexes:
            test_user = user_texts[test_index]
            detail = ""
            if test_user and test_user in blobs[train_index]:
                detail = f"test row {test_index} user text is inside train row {train_index} text"
            elif train_user and train_user in blobs[test_index]:
                detail = f"train row {train_index} user text is inside test row {test_index} text"
            if detail:
                global_problems.append(f"split text leak: {detail}")
                _add_problem(by_index[train_index], f"split leak: {detail}")
                _add_problem(by_index[test_index], f"split leak: {detail}")

    passing = [
        report.row for report in results if report.ok and report.row is not None
    ]
    kind_counts = Counter(row.kind for row in passing)
    split_counts = Counter(row.split for row in passing)
    return DatasetReport(
        rows=results,
        global_problems=global_problems,
        coverage=compute_coverage(passing),
        counts_by_kind=dict(sorted(kind_counts.items())),
        counts_by_split=dict(sorted(split_counts.items())),
        input_rows=len(rows),
    )


# ---------------------------------------------------------------------------
# I/O and CLI
# ---------------------------------------------------------------------------


def load_jsonl(path: str | Path) -> list[object]:
    """Read a JSONL file into raw values; blank lines are skipped."""
    rows: list[object] = []
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{lineno}: invalid JSON: {exc.msg}") from exc
    return rows


def _write_validated(rows: list[Qwen4DatasetRow], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            validated = row.model_copy(update={"validated": True})
            payload = validated.model_dump(mode="json", exclude_none=True)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            written += 1
    return written


def _print_report(report: DatasetReport, *, require_coverage: bool) -> None:
    print(
        f"rows: {report.input_rows}  validated: {len(report.validated_rows)}  "
        f"failed: {len(report.failures)}"
    )
    if report.failures:
        print("FAILED ROWS:")
        for failure in report.failures:
            label = f"row[{failure.index}]"
            if failure.kind:
                label += f" kind={failure.kind}"
            if failure.seed_key:
                label += f" seed={failure.seed_key}"
            if failure.id:
                label += f" id={failure.id}"
            print(f"  {label}")
            for problem in failure.problems:
                print(f"    - {problem}")
    if report.global_problems:
        print("DATASET PROBLEMS:")
        for problem in report.global_problems:
            print(f"  - {problem}")
    print("COVERAGE:")
    print(
        f"  rows_total={report.coverage.rows_total} "
        f"rows_test={report.coverage.rows_test} "
        f"kinds={','.join(report.coverage.kinds_present) or '-'} "
        f"domains={','.join(report.coverage.domains_present) or '-'} "
        f"six_tool_train={report.coverage.six_tool_tool_call_train} "
        f"six_tool_test={report.coverage.six_tool_tool_call_test}"
    )
    for problem in report.coverage.problems:
        print(f"  - {problem}")
    if not require_coverage:
        print("  (coverage gate disabled)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rewrite_dataset.qwen4_dataset",
        description="Validate the Qwen4 native dataset (contract §11.2).",
    )
    parser.add_argument("candidates", help="candidate JSONL file")
    parser.add_argument("--out", help="write only passing rows with validated=true")
    parser.add_argument("--report", help="write the JSON validation report here")
    parser.add_argument(
        "--require-coverage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fail when coverage quotas are unmet (default: on)",
    )
    args = parser.parse_args(argv)

    try:
        raw_rows = load_jsonl(args.candidates)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 1

    report = validate_dataset(raw_rows)
    _print_report(report, require_coverage=bool(args.require_coverage))

    if args.out:
        written = _write_validated(report.validated_rows, Path(args.out))
        print(f"wrote {written} validated row(s) -> {args.out}")
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"report -> {args.report}")

    rows_ok = not report.failures and not report.global_problems
    coverage_ok = report.coverage.ok or not args.require_coverage
    return 0 if rows_ok and coverage_ok else 1


__all__ = [
    "DOMAINS",
    "MIN_DOMAINS",
    "MIN_ROWS",
    "MIN_SIX_TOOL_TEST",
    "MIN_SIX_TOOL_TRAIN",
    "MIN_TEST_ROWS",
    "Coverage",
    "DatasetReport",
    "RowReport",
    "compute_coverage",
    "is_six_tool_call",
    "load_jsonl",
    "main",
    "row_domains",
    "validate_dataset",
    "validate_row",
]


if __name__ == "__main__":
    raise SystemExit(main())
