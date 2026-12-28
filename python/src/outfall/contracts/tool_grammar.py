"""A GBNF grammar that makes a malformed tool call unexpressible.

Phase 2 (docs/history/ROADMAP.md §2) starts here rather than with the fine-tune,
because the measured failure is a *shape* failure and a grammar removes a shape
failure for free. Of eleven call rows in the baseline, six were a correct call
followed by a **fabricated tool result** — the parser refuses those, because a
call counts only when it is the whole reply (docs/WORKER-CONTRACT.md §5). No
amount of training data fixes that as cheaply as making it ungrammatical.

What the grammar constrains, and why each one maps to a measured rate:

* **The call is terminal.** `root` commits to either a call or prose on the
  first non-space character, and the call branch ends at `<|/tool_call|>`. A
  model cannot append a result, an explanation, or a second thought to a call
  it has just made. This is the six-of-eleven failure.
* **`name` is a literal alternation of the tools actually offered.** A call for
  a tool nobody offered becomes unreachable instead of merely being rejected
  later — that is `six_tool_call%`, the right tool out of six.
* **A call cannot open with a name-prefixed pseudo-call either.** A model that
  wants to write a call as ``write {"path": …}`` is held to the real call
  shapes: the bare array, or the whole-reply prefixed wrapper
  ``write {"name": "write", "arguments": {…}}`` the parser accepts (measured on
  granite-4.0-1b at `tool_choice: auto`). The prose branch may not begin with an
  offered tool name followed by ``{`` or ``(``, so the pseudo-call that stalled
  harness loops is unreachable while ordinary prose that starts with a tool name
  ("write is a tool …") remains expressible.
* **Argument *keys* come from that tool's own schema**, correlated with the
  name rather than pooled across tools. The worker used to guess key names when
  it did not know them; now an invented key cannot be emitted. That is the
  input half of `exact_call%`.
* **The constrained form is a bare JSON array — the one the dataset trains.**
  This is the shape `tools/rewrite_dataset/build.py` writes as the target for
  every `tool_call` row, and it is that shape for a reason the protocol module
  records: both runtimes *hide generated special tokens from returned text*, so
  a model emitting `<|tool_call|>` produces a reply with the tag stripped and
  the parser sees the bare array regardless. A grammar demanding the tagged
  form would therefore fight the weights and depend on whether special tokens
  survive detokenisation — two ways to be wrong at once. The grammar follows
  the dataset, so the constraint and the training agree.

What it deliberately does **not** constrain, by default: whether this turn
should be a call at all. The worker's prose turns are half the contract —
`no_tool_needed` and `tool_absent` are failures when they produce a call — so
prose stays reachable and the decision stays the model's. A grammar that forced
a call would buy `six_tool_call%` by destroying the other rates, which the
release bar exists to prevent.

Two caller decisions may narrow that, and only those: `tool_choice: "required"`
removes the prose branch, and `parallel_tool_calls: false` admits exactly one
call. Both are the request's own words, not the router guessing what the model
should do.

Two known constraints, stated rather than discovered later:

* prose cannot *start* with `<`, `[` or `{`. `[` and `{` are what make the call
  branch exclusive and therefore terminal; `<` is excluded as well so a tagged
  span cannot open a reply, which would otherwise let a model emit a tagged
  call plus a fabricated result and have the parser read the whole thing as
  prose — the failure this module exists to remove, coming back through a side
  door. All three are fine anywhere after the first character, and a reply may
  start with a backtick, so a fenced code block as an answer still works.
* required arguments are not enforced. Requiring them means enumerating key
  permutations, which is exponential in a schema's size; the parser and the
  harness both validate arguments anyway. Keys are constrained, presence is not.

Everything here is pure, and the rules are generated from the same
`bare_definitions` the prompt renderer uses, so the grammar and the bytes the
model sees cannot describe different tools.
"""

from __future__ import annotations

import json
import re
from typing import Any

from outfall.contracts.worker_protocol import bare_definitions

#: Characters prose may not begin with. `[` and `{` open the call form the
#: grammar constrains, so excluding them is what makes the call branch
#: exclusive and therefore terminal. `<` opens a tagged span, which the parser
#: also reads as a call — allowing prose to start with one would reopen the
#: call-plus-fabricated-result failure. A backtick is *not* here: a fenced
#: block is a legitimate way to begin an answer, and a fenced call with a tail
#: is read as text by the parser anyway.
CALL_OPENERS = "<[{"

#: The JSON value rules, verbatim. Standard GBNF, written out rather than
#: generated so the grammar text is stable and diffable.
_JSON_RULES = """
value   ::= object | array | string | number | "true" | "false" | "null"
object  ::= "{" ws ( string ws ":" ws value ( ws "," ws string ws ":" ws value )* ws )? "}"
array   ::= "[" ws ( value ( ws "," ws value )* ws )? "]"
string  ::= "\\"" char* "\\""
char    ::= [^"\\\\] | "\\\\" escape
escape  ::= ["\\\\/bfnrt] | "u" hex hex hex hex
hex     ::= [0-9a-fA-F]
number  ::= "-"? int frac? exp?
int     ::= "0" | [1-9] [0-9]*
frac    ::= "." [0-9]+
exp     ::= [eE] [-+]? [0-9]+
ws      ::= [ \\t\\n\\r]*
"""


def gbnf_literal(text: str) -> str:
    """A Python string as a GBNF double-quoted literal."""
    out = text.replace("\\", "\\\\").replace('"', '\\"')
    out = out.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
    return f'"{out}"'


def _json_string_literal(value: str) -> str:
    """A Python string as a GBNF literal for its JSON-encoded UTF-8 text.

    Tool names and argument keys are emitted inside JSON strings on the wire,
    so quotes, backslashes and control characters must appear JSON-escaped in
    the grammar's literal too — otherwise the grammar rejects the exact call
    `parse_worker_reply` accepts.
    """
    return gbnf_literal(json.dumps(value, ensure_ascii=False))


_PREFIXABLE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.:-]*$")


def _class_escape(chars: str) -> str:
    """Characters as the inside of a GBNF ``[...]`` class, escaped and deduped."""
    out: list[str] = []
    for ch in dict.fromkeys(chars):
        if ch in "\\]^-":
            out.append("\\" + ch)
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        else:
            out.append(ch)
    return "".join(out)


def _name_variants(name: str) -> list[str]:
    """The tool name with its first letter in either case, deduped.

    Small models capitalise the name they prefix ("Write{…}"); the canonical
    name inside the call object is unchanged, so this is the same call.
    """
    if not name:
        return []
    lower = name[:1].lower() + name[1:]
    upper = name[:1].upper() + name[1:]
    return list(dict.fromkeys([name, lower, upper]))


def _prose_guard_rules(names: list[str]) -> tuple[str, list[str]]:
    """GBNF rules for prose that cannot begin with ``<tool name> {``.

    Measured failure (granite-4.0-1b, `tool_choice: auto`): the model answered
    with a pseudo-call starting with the tool name — ``write({"path": …})`` or
    ``write {"name": …}`` — instead of entering the call branch. The call branch
    is opened by ``[`` (or, now, a valid prefixed call), so a reply beginning
    with a tool name followed by a brace is the prose branch stealing a call.
    This is a trie over the offered names: matching a name is fine ("write is a
    tool"), whitespace after it is fine, or ending right there is fine; only
    ``{`` or ``(`` after the name (with optional whitespace) is unreachable.
    """
    root: dict[str, Any] = {"terminal": False, "children": {}}
    for tool_name in names:
        node = root
        for ch in tool_name:
            node = node["children"].setdefault(ch, {"terminal": False, "children": {}})
        node["terminal"] = True
    rules: list[str] = []

    def emit(node: dict[str, Any], *, is_root: bool) -> str:
        index = len(rules)
        rules.append("")  # filled after the children so ids are stable
        rule_name = f"prose-{index}"
        children: dict[str, dict[str, Any]] = node["children"]
        alts: list[str] = []
        for ch, child in children.items():
            alts.append(f"{gbnf_literal(ch)} {emit(child, is_root=False)}")
        if node["terminal"]:
            # After a complete tool name: optional whitespace, then end or a
            # character that is not `{` / `(`. A brace here is the pseudo-call.
            excl = _class_escape("( {" + " \t\n\r")
            alts.append(f"ws ( [^{excl}] prose-tail )?")
        else:
            excluded = "".join(children)
            if is_root:
                # The original rule: prose may not begin with a call opener,
                # and it is never empty — an empty grammar would make EOS a
                # valid first token and the model would stop its turn at once.
                excluded += CALL_OPENERS + " \t\n\r"
                alts.append(f"[^{_class_escape(excluded)}] prose-tail")
            elif children:
                # A deeper prefix may end there ("wri"), so the divergence is
                # optional; only the root must consume a character.
                alts.append(f"( [^{_class_escape(excluded)}] prose-tail )?")
            else:  # pragma: no cover - a trie node always has children
                alts.append("prose-tail")
        rules[index] = f"{rule_name} ::= " + " | ".join(alts)
        return rule_name

    root_id = emit(root, is_root=True)
    return root_id, rules


def _property_names(parameters: Any) -> list[str] | None:
    """Argument keys a tool's schema declares, in schema order.

    Three outcomes, and the difference matters:

    * a list of keys — constrain argument keys to exactly those;
    * an empty list — no arguments, so `{}` is the only valid value. Note that
      `bare_definitions` normalises a *missing* `parameters` to
      ``{"type": "object", "properties": {}}``, so this case also covers a tool
      that declared nothing. That is deliberate: the prompt the model reads is
      rendered from the same normalised definition, so it has already been told
      the tool takes no arguments, and the grammar agreeing with the prompt is
      exactly the property this module is for;
    * `None` — `properties` is present but not readable as an object. Leave
      arguments unconstrained rather than blocking a tool over a malformed
      schema we did not write.
    """
    if not isinstance(parameters, dict):
        return None
    props = parameters.get("properties")
    if not isinstance(props, dict):
        return None
    return [name for name in props if isinstance(name, str) and name]


def tool_call_grammar(
    tools: Any,
    *,
    require_call: bool = False,
    max_calls: int | None = None,
) -> str | None:
    """A GBNF grammar for one worker turn, or None if no tools were offered.

    None rather than a permissive grammar: with no tools there is no call to
    shape, and sending a grammar that only admits prose would be a constraint
    with no purpose and a new way to be wrong.

    ``require_call`` is the caller's ``tool_choice: "required"``: the prose
    branch is removed, so this turn cannot end without a call. ``max_calls`` is
    the caller's ``parallel_tool_calls: false``: the array admits exactly one
    call. Both are requests the harness made, not guesses about what the model
    should do; a caller that says neither keeps the original two branches.
    """
    definitions = bare_definitions(tools)
    if not definitions:
        return None

    array_rule = (
        '"[" ws call ws "]" ws'
        if max_calls == 1
        else '"[" ws call ( ws "," ws call )* ws "]" ws'
    )
    root = "root ::= ws tool-call" if require_call else "root ::= ws ( tool-call | prose )"
    lines: list[str] = [
        "# Generated by outfall.contracts.tool_grammar — one worker turn.",
        "# A call is the whole reply: nothing can follow the closing bracket.",
        "",
        root,
        "",
    ]
    prefixed: list[str] = []
    prefixed_rules: list[str] = []
    for i, definition in enumerate(definitions):
        name_text = definition["name"]
        name_literal = _json_string_literal(name_text)
        wrapper = (
            f"\"{{\" ws {_json_string_literal('name')} ws \":\" ws {name_literal} "
            f"ws \",\" ws {_json_string_literal('arguments')} ws \":\" ws args-{i} ws \"}}\""
        )
        lines.append(f"call-{i} ::= {wrapper}")
        # `write {"name": "write", "arguments": {…}}`: the name is repeated, so
        # the turn is unambiguous; the parser accepts this whole-reply form. A
        # leading capital ("Write{…}") is the same call and is admitted here.
        prefixable = [
            variant
            for variant in _name_variants(name_text)
            if _PREFIXABLE_NAME_RE.match(variant)
        ]
        for v, variant in enumerate(prefixable):
            prefixed.append(f"prefixed-{i}-{v}")
            prefixed.append(f"prefixed-p-{i}-{v}")
            prefixed_rules.append(
                f"prefixed-{i}-{v} ::= {gbnf_literal(variant)} ws {wrapper} ws"
            )
            prefixed_rules.append(
                f"prefixed-p-{i}-{v} ::= {gbnf_literal(variant)} ws \"(\" ws {wrapper} ws \")\" ws"
            )

    # A call opened by `[` (the dataset target), a single canonical object,
    # a fenced block around either (how small models often answer JSON), or
    # the tool's own name repeated before the canonical object (the measured
    # granite-4.0-1b shape).
    lines.append(
        "tool-call ::= " + " | ".join(["array-call", "object-call", "fenced-call", *prefixed])
    )
    lines.append(f"array-call ::= {array_rule}")
    lines.append("object-call ::= call ws")
    lines.append(
        'fenced-call ::= "```" [A-Za-z0-9_-]* ws ( array-call | object-call ) ws "```" ws'
    )
    lines.extend(prefixed_rules)
    lines.append("")
    lines.append("call ::= " + " | ".join(f"call-{i}" for i in range(len(definitions))))
    lines.append("")

    lines.append("")
    for i, definition in enumerate(definitions):
        keys = _property_names(definition.get("parameters"))
        if keys is None:
            # Schema unreadable: any JSON object, rather than blocking the tool.
            lines.append(f"args-{i} ::= object")
            continue
        if not keys:
            # The schema says this tool takes no arguments, so `{}` is the only
            # valid value. Falling back to `object` here would let the model
            # invent arguments for a tool that has none.
            lines.append(f'args-{i} ::= "{{" ws "}}"')
            continue
        lines.append(f'args-{i} ::= "{{" ws ( kv-{i} ( ws "," ws kv-{i} )* ws )? "}}"')
        lines.append(f"kv-{i} ::= key-{i} ws \":\" ws value")
        lines.append(f"key-{i} ::= " + " | ".join(_json_string_literal(k) for k in keys))

    if require_call:
        lines += ["", _JSON_RULES.strip(), ""]
        return "\n".join(lines)

    # Prose: anything that does not open a call form. The guard trie excludes
    # a leading call opener and a leading `<tool name> {` pseudo-call; after
    # that everything is allowed.
    guard_names = [variant for d in definitions for variant in _name_variants(d["name"])]
    guard_root, guard_rules = _prose_guard_rules(guard_names)
    lines += [
        "",
        f"prose ::= {guard_root}",
        *guard_rules,
        "prose-tail ::= [^\\x00]*",
        _JSON_RULES.strip(),
        "",
    ]
    return "\n".join(lines)


__all__ = ["CALL_OPENERS", "gbnf_literal", "tool_call_grammar"]
