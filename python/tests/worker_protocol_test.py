"""The worker's wire format, pinned byte for byte.

These tests are the training contract's teeth: the dataset builder imports the
same `render_worker_prompt`, so any change that would move the bytes the model
sees at inference fails here first. The expected strings below are written out
literally on purpose — a test that recomputes the renderer cannot catch a
renderer that moved.
"""

from __future__ import annotations

import json
import time

from outfall.contracts.worker_protocol import (
    TOOLS_SYSTEM_LINE,
    bare_definitions,
    call_syntax_hint,
    history_tool_names,
    offered_tool_names,
    parse_worker_reply,
    render_worker_prompt,
)

WEATHER = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather in a given city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "The city"}},
                "required": ["city"],
            },
        },
    }
]

WRITE_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "write",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    }
]

WEATHER_BLOCK = (
    '<|tool|>[{"name": "get_current_weather", "description": "Get the current weather in a '
    'given city", "parameters": {"type": "object", "properties": {"city": {"type": "string", '
    '"description": "The city"}}, "required": ["city"]}}]<|/tool|>'
)
WEATHER_HINT = (
    'To call a tool, the whole reply must be only a JSON array of objects, each with "name" '
    '(one of: get_current_weather) and "arguments" (an object of that tool\'s parameters); no '
    "other text. Call a tool only when one is needed; otherwise answer directly in plain text."
)
READ_HINT = (
    'To call a tool, the whole reply must be only a JSON array of objects, each with "name" '
    '(one of: read) and "arguments" (an object of that tool\'s parameters); no other text. '
    "Call a tool only when one is needed; otherwise answer directly in plain text."
)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_render_puts_bare_tools_on_the_system_message() -> None:
    """The wrapper shape is what corrupts the model — it must never be rendered."""
    prompt = render_worker_prompt(
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Weather in Paris?"},
        ],
        WEATHER,
    )
    assert prompt == (
        f"<|system|>You are terse.{WEATHER_BLOCK}\n{WEATHER_HINT}<|end|>"
        "<|user|>Weather in Paris?<|end|>"
        "<|assistant|>"
    )
    assert '"type": "function"' not in prompt


def test_render_synthesizes_the_default_system_line_when_tools_have_no_system() -> None:
    prompt = render_worker_prompt([{"role": "user", "content": "Weather in Paris?"}], WEATHER)
    assert prompt == (
        f"<|system|>{TOOLS_SYSTEM_LINE}{WEATHER_BLOCK}\n{WEATHER_HINT}<|end|>"
        "<|user|>Weather in Paris?<|end|>"
        "<|assistant|>"
    )


def test_render_without_tools_is_plain_messages() -> None:
    prompt = render_worker_prompt(
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Capital of France?"},
        ]
    )
    assert prompt == "<|system|>You are terse.<|end|><|user|>Capital of France?<|end|><|assistant|>"


def test_render_history_carries_calls_and_results() -> None:
    """A harness turn with history: the call it made and the result it got."""
    prompt = render_worker_prompt(
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Read a.txt"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"file_path": "a.txt"}'},
                    }
                ],
            },
            {"role": "tool", "content": "hello"},
            {"role": "user", "content": "What did it say?"},
        ],
        [
            {
                "type": "function",
                "function": {"name": "read", "description": "Read a file", "parameters": {}},
            }
        ],
    )
    assert prompt == (
        "<|system|>You are terse."
        '<|tool|>[{"name": "read", "description": "Read a file", "parameters": {}}]<|/tool|>'
        f"\n{READ_HINT}"
        "<|end|>"
        "<|user|>Read a.txt<|end|>"
        '<|assistant|><|tool_call|>[{"name": "read", "arguments": {"file_path": "a.txt"}}]<|/tool_call|>'
        "<|end|>"
        "<|tool|>hello<|end|>"
        "<|user|>What did it say?<|end|>"
        "<|assistant|>"
    )


def test_render_joins_part_lists_and_keeps_bare_and_wrapped_tools_equal() -> None:
    wrapped = render_worker_prompt([{"role": "user", "content": [{"type": "text", "text": "hi"}]}], WEATHER)
    bare = render_worker_prompt(
        [{"role": "user", "content": "hi"}], bare_definitions(WEATHER)
    )
    assert wrapped == bare
    assert "<|user|>hi<|end|>" in wrapped


def test_render_without_tools_carries_no_call_hint() -> None:
    """The completion-only prompt path must not teach a call when none is offered."""
    prompt = render_worker_prompt(
        [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}]
    )
    assert "To call a tool" not in prompt
    assert "<|tool|>" not in prompt


def test_the_call_hint_teaches_the_wire_shape_and_the_offered_names() -> None:
    """F11: the prompt, not just the grammar, has to teach the exact call shape.

    Without it three field-tested GGUF workers answered `tool_choice: auto` in
    prose. The hint names the whole-reply JSON array, the `name`/`arguments`
    keys, the offered tools, and leaves prose as the no-tool answer.
    """
    hint = call_syntax_hint(bare_definitions(WEATHER))
    assert hint == WEATHER_HINT
    assert '"name"' in hint and '"arguments"' in hint
    assert "whole reply" in hint and "JSON array" in hint
    assert "no other text" in hint
    assert "get_current_weather" in hint
    assert "answer directly in plain text" in hint


def test_the_call_hint_has_no_copyable_placeholder_value() -> None:
    """F13: a literal sample like `"path":"x"` gets copied as a real path."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "description": "Write a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                },
            },
        }
    ]
    hint = call_syntax_hint(bare_definitions(tools))
    assert '"path"' not in hint
    assert '"content"' not in hint
    assert '"x"' not in hint
    assert "write" in hint
    # The whole prompt carries the tool's real property names only in its schema,
    # never as a filled-in sample value.
    prompt = render_worker_prompt([{"role": "user", "content": "write hello"}], tools)
    assert '"path": "x"' not in prompt
    assert '"path":"x"' not in prompt


def test_call_hint_lists_only_the_narrowed_tool() -> None:
    """A named `tool_choice` narrows the surface before rendering: one name."""
    prompt = render_worker_prompt(
        [{"role": "user", "content": "Weather in Paris?"}],
        [WEATHER[0]],
    )
    assert "(one of: get_current_weather)" in prompt


def test_bare_definitions_keeps_the_schema_and_drops_the_wrapper() -> None:
    assert bare_definitions(WEATHER) == [
        {
            "name": "get_current_weather",
            "description": "Get the current weather in a given city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "The city"}},
                "required": ["city"],
            },
        }
    ]
    assert offered_tool_names(WEATHER) == {"get_current_weather"}
    assert offered_tool_names("nonsense") == set()


def test_history_tool_names_reads_calls_out_of_the_conversation() -> None:
    messages = [
        {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": "{}"}}]},
        {"role": "user", "content": "again"},
    ]
    assert history_tool_names(messages) == {"read"}


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def _canonical(name: str, arguments: str) -> dict:
    return {"id": "call_0", "type": "function", "function": {"name": name, "arguments": arguments}}


def test_parse_the_model_natural_form() -> None:
    """The bytes phi4-mini actually produced, measured on the codespace host."""
    reply = parse_worker_reply('[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]', WEATHER)
    assert reply.kind == "tool_calls"
    assert reply.text == ""
    assert reply.tool_calls == [_canonical("get_current_weather", '{"city":"Paris"}')]


def test_parse_a_single_call_object() -> None:
    reply = parse_worker_reply('{"name": "get_current_weather", "arguments": {"city": "Paris"}}', WEATHER)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls == [_canonical("get_current_weather", '{"city":"Paris"}')]


def test_parse_a_tagged_span() -> None:
    text = '<|tool_call|>[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]<|/tool_call|>'
    reply = parse_worker_reply(text, WEATHER)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls == [_canonical("get_current_weather", '{"city":"Paris"}')]


def test_parse_a_fenced_block() -> None:
    text = '```json\n[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]\n```'
    reply = parse_worker_reply(text, WEATHER)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls == [_canonical("get_current_weather", '{"city":"Paris"}')]


def test_parse_two_calls() -> None:
    tools = [
        {"type": "function", "function": {"name": "read", "parameters": {}}},
        {"type": "function", "function": {"name": "bash", "parameters": {}}},
    ]
    text = '[{"name": "read", "arguments": {"file_path": "a"}}, {"name": "bash", "arguments": {"command": "ls"}}]'
    reply = parse_worker_reply(text, tools)
    assert [c["function"]["name"] for c in reply.tool_calls] == ["read", "bash"]
    assert [c["id"] for c in reply.tool_calls] == ["call_0", "call_1"]


def test_parse_a_tagged_call_after_a_short_action_report() -> None:
    """A multi-file agent turn narrates the last result, then makes the next call.

    Measured on granite-4.0-1b through Pi: after a successful `write`, the next
    reply was ``Successfully wrote to index.html<|tool|>[{…}]<|/tool_call|>`` —
    the definitions opener, the call closer. The action report is kept as
    `content` (standard OpenAI allows content plus tool_calls); the call runs.
    """
    text = (
        "Successfully wrote to index.html"
        '<|tool|>[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]<|/tool_call|>'
    )
    reply = parse_worker_reply(text, WEATHER)
    assert reply.kind == "tool_calls"
    assert reply.text == "Successfully wrote to index.html"
    assert reply.tool_calls == [_canonical("get_current_weather", '{"city":"Paris"}')]


def test_parse_tagged_call_after_a_turn_end_marker_keeps_only_pre_marker_text() -> None:
    """A terminal marker in the action report ends content; the call still runs.

    The stream filter cuts at the same `TURN_END_TOKENS` marker, so the parser
    cutting the prefix keeps `result.text` equal to what was streamed.
    """
    call = '[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]'
    for marker in ("<|deploy|>", "<|task_end|>", "</assistant>"):
        text = f"Hello{marker}world<|tool_call|>{call}<|/tool_call|>"
        reply = parse_worker_reply(text, WEATHER)
        assert reply.kind == "tool_calls", marker
        assert reply.text == "Hello", marker
        assert reply.tool_calls == [_canonical("get_current_weather", '{"city":"Paris"}')]


def test_parse_refuses_text_after_a_tagged_call() -> None:
    """The fabricated-result failure: nothing may follow the call."""
    text = (
        '<|tool_call|>[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]'
        "<|/tool_call|>\nResult: 18C and sunny"
    )
    assert parse_worker_reply(text, WEATHER).kind == "text"


def test_parse_refuses_a_long_answer_with_a_call_appended() -> None:
    """A real answer with an example call appended is an answer, not an action."""
    text = "Here is how tool calling works. " * 20
    text += '<|tool_call|>[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]<|/tool_call|>'
    assert parse_worker_reply(text, WEATHER).kind == "text"


def test_parse_refuses_a_definitions_echo_in_tool_tags() -> None:
    """`<|tool|>…<|/tool|>` also wraps definitions; a definition is not a call."""
    echo = (
        '<|tool|>[{"name": "get_current_weather", "description": "Get the weather", '
        '"parameters": {"type": "object"}}]<|/tool|>'
    )
    assert parse_worker_reply(echo, WEATHER).kind == "text"


def test_parse_keeps_prose_as_prose() -> None:
    text = "You would need a weather service. A call would look like "
    text += '[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]'
    reply = parse_worker_reply(text, WEATHER)
    assert reply.kind == "text"
    assert reply.text == text
    assert reply.tool_calls == []


def test_parse_refuses_a_tool_that_was_not_offered() -> None:
    reply = parse_worker_reply('[{"name": "delete_everything", "arguments": {}}]', WEATHER)
    assert reply.kind == "text"


def test_parse_refuses_a_definition_echo() -> None:
    """Definitions have name/description/parameters and no arguments: not a call."""
    echo = (
        '[{"name": "get_current_weather", "description": "Get the weather", '
        '"parameters": {"type": "object"}}]'
    )
    assert parse_worker_reply(echo, WEATHER).kind == "text"


def test_parse_is_all_or_nothing() -> None:
    text = (
        '[{"name": "get_current_weather", "arguments": {"city": "Paris"}}, '
        '{"name": "not_offered", "arguments": {}}]'
    )
    assert parse_worker_reply(text, WEATHER).kind == "text"


def test_parse_refuses_a_prose_pseudo_call() -> None:
    """F11/F13: a prose pseudo-call is not a call, even with a literal path."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                },
            },
        }
    ]
    for text in (
        'write({"path": "x", "content": "hi"})',
        'write({"path":"x"})',
        "write({...})",
        '\nwrite({"path": "x"})',
        'I will call write({"path": "x"})',
    ):
        reply = parse_worker_reply(text, tools)
        assert reply.kind == "text", text
        assert reply.text == text
        assert reply.tool_calls == []


def test_parse_accepts_the_measured_name_prefixed_call() -> None:
    """Granite-4.0-1b at `tool_choice: auto` prefixes the name redundantly.

    The inner object is the canonical whole-reply call, so the prefix is a
    harmless duplicate rather than prose. This is the measured shape from
    llama.cpp b11724; the F11/F13 refusal of an arguments-only pseudo-call stays.
    """
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                },
            },
        }
    ]
    for text in (
        'write {"name": "write", "arguments": {"path": "index.html", "content": "hi"}}',
        'write{"name":"write","arguments":{"path":"index.html","content":"hi"}}',
        'Write{"name": "write", "arguments": {"path": "index.html", "content": "hi"}}',
        'write({"name": "write", "arguments": {"path": "index.html", "content": "hi"}})',
        '```json\nwrite {"name": "write", "arguments": {"path": "index.html"}}\n```',
        '\n  write {"name": "write", "arguments": {"path": "index.html"}}\n',
    ):
        reply = parse_worker_reply(text, tools)
        assert reply.kind == "tool_calls", text
        assert reply.text == ""
        assert reply.tool_calls[0]["function"]["name"] == "write"
        assert json.loads(reply.tool_calls[0]["function"]["arguments"])["path"] == "index.html"


def test_parse_refuses_a_mismatched_or_incomplete_name_prefix() -> None:
    """The prefix only counts when it repeats the call, not as a free name."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            },
        }
    ]
    for text in (
        # inner name disagrees with the prefix
        'write {"name": "read", "arguments": {"path": "x"}}',
        # no inner name: an arguments-only pseudo-call is still prose
        'write {"path": "x"}',
        # a definition echo is not a call
        'write {"name": "write", "description": "Write a file"}',
        # a tool nobody offered
        'read {"name": "read", "arguments": {"path": "x"}}',
        # prose with a tail
        'I will write {"name": "write", "arguments": {"path": "x"}}',
    ):
        reply = parse_worker_reply(text, tools)
        assert reply.kind == "text", text


def test_parse_requires_a_tool_set() -> None:
    assert parse_worker_reply('[{"name": "get_current_weather", "arguments": {}}]', None).kind == "text"
    assert parse_worker_reply("", WEATHER).kind == "text"


def test_parse_accepts_a_name_from_the_conversation_history() -> None:
    text = '[{"name": "read", "arguments": {"file_path": "a"}}]'
    assert parse_worker_reply(text, []).kind == "text"
    reply = parse_worker_reply(text, [], extra_names={"read"})
    assert reply.kind == "tool_calls"
    assert reply.tool_calls[0]["function"]["name"] == "read"


def test_parse_round_trips_through_render() -> None:
    """What the model is expected to say, fed back: the same call comes out."""
    prompt = render_worker_prompt([{"role": "user", "content": "Weather in Paris?"}], WEATHER)
    assert prompt.endswith("<|assistant|>")
    reply = parse_worker_reply('[{"name": "get_current_weather", "arguments": {"city": "Paris"}}]', WEATHER)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls[0]["function"]["name"] == "get_current_weather"

def test_parse_accepts_fenced_call_missing_closing_fence() -> None:
    """Measured: Ministral emitted a fenced call but dropped the closing fence."""
    tools = WRITE_TOOL
    text = (
        "```json\n[\n  {\n    \"name\": \"write\",\n"
        '    "arguments": {"path": "index.html", "content": "<h1>ok</h1>"}\n  }\n]'
    )
    reply = parse_worker_reply(text, tools)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls[0]["function"]["name"] == "write"


def test_parse_repairs_invalid_json_escape_and_missing_brace() -> None:
    """Measured: model emitted JS-style invalid escape and missed one closing brace."""
    tools = WRITE_TOOL
    text = (
        "```json\n[\n  {\n    \"name\": \"write\",\n"
        "    \"arguments\": {\"path\": \"index.html\", \"content\": \"Time\\'s up!\"}\n  }\n]\n```"
    )
    reply = parse_worker_reply(text, tools)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls[0]["function"]["name"] == "write"


def test_parse_repairs_raw_control_char_in_string() -> None:
    """Measured: model emitted a raw newline inside a JSON string value."""
    tools = WRITE_TOOL
    text = (
        "```json\n[\n  {\n    \"name\": \"write\",\n"
        '    "arguments": {"path": "x.txt", "content": "hello\nworld"}\n  }\n]\n```'
    )
    reply = parse_worker_reply(text, tools)
    assert reply.kind == "tool_calls"
    args = json.loads(reply.tool_calls[0]["function"]["arguments"])
    assert args["path"] == "x.txt"
    assert "hello" in args["content"] and "world" in args["content"]


def test_parse_accepts_a_call_with_a_trailing_protocol_token() -> None:
    """Measured: Ministral leaked `<|/tool|>` after a bare/fenced JSON call."""
    tools = WRITE_TOOL
    text = '[{"name": "write", "arguments": {"path": "x", "content": "y"}}]<|/tool|>'
    reply = parse_worker_reply(text, tools)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls[0]["function"]["name"] == "write"


def test_parse_accepts_a_fenced_call_with_a_trailing_protocol_token() -> None:
    """The leaked end token can follow the closing fence as well as the JSON."""
    text = (
        '```json\n[{"name": "write", "arguments": {"path": "x", "content": "y"}}]\n```'
        "<|/tool|>"
    )
    reply = parse_worker_reply(text, WRITE_TOOL)
    assert reply.kind == "tool_calls"
    assert reply.tool_calls[0]["function"]["name"] == "write"


def test_parse_prefixed_call_is_deterministic_with_case_colliding_names() -> None:
    """Two offered names differing only in case still give a stable answer."""
    tools = [
        {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
        {"name": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}},
    ]
    for inner in ("write", "Write"):
        reply = parse_worker_reply(
            f'write {{"name": "{inner}", "arguments": {{"path": "x"}}}}', tools
        )
        assert reply.kind == "tool_calls"
        assert reply.tool_calls[0]["function"]["name"] == inner


def test_parser_survives_pathological_json() -> None:
    """Untrusted model text: deep nesting, mismatched closers and unclosed strings."""
    for bad in (
        "[" * 20000 + "]" * 20000,
        "[" * 20000 + "}" * 20000,
        '{"name": "write", "arguments": {"content": "unterminated',
        "\\'" * 5000,
    ):
        reply = parse_worker_reply(bad, WRITE_TOOL)
        assert reply.kind == "text"


# ---------------------------------------------------------------------------
# Output hygiene — template end tokens in local plain text
# ---------------------------------------------------------------------------


def test_strip_template_end_tokens_cuts_every_known_token() -> None:
    from outfall.contracts.worker_protocol import (
        TEMPLATE_END_TOKENS,
        TURN_END_TOKENS,
        strip_template_end_tokens,
    )

    assert set(TEMPLATE_END_TOKENS) >= {
        "</|assistant|>",
        "</assistant>",
        "</response>",
        "<|im_end|>",
        "<|eot_id|>",
        "<|end|>",
        "<|endoftext|>",
        "</s>",
    }
    assert set(TURN_END_TOKENS) >= {
        "<|task_end|>",
        "<|deploy|>",
        *TEMPLATE_END_TOKENS,
    }
    for token in TEMPLATE_END_TOKENS:
        if token == "</s>":
            # `</s>` is also an HTML/SGML close tag: only a trailing marker
            # ends the turn, inline text continues.
            assert strip_template_end_tokens("hello</s>") == "hello"
            assert strip_template_end_tokens("hello</s>   ") == "hello"
            assert strip_template_end_tokens("</s>hello") == "</s>hello"
            assert strip_template_end_tokens("mid</s>dle") == "mid</s>dle"
            continue
        assert strip_template_end_tokens(f"hello{token}") == "hello", token
        assert strip_template_end_tokens(f"{token}hello") == "", token
        assert strip_template_end_tokens(f"mid{token}dle") == "mid", token


def test_turn_end_tokens_cut_like_the_router_and_trim_debris() -> None:
    """Shared terminal markers cut; dangling `<|`/`</` prefixes are trimmed."""
    from outfall.contracts.worker_protocol import (
        TURN_END_TOKENS,
        clean_local_output,
        strip_template_end_tokens,
        strip_trailing_end_tokens,
    )

    for token in TURN_END_TOKENS:
        if token == "</s>":
            continue
        assert strip_template_end_tokens(f"hello{token}") == "hello", token
        assert strip_template_end_tokens(f"{token}hello") == "", token
        assert strip_template_end_tokens(f"mid{token}dle") == "mid", token
    assert strip_template_end_tokens("Paris<|task_end|>Paris") == "Paris"
    assert strip_template_end_tokens("DELEGATE x<|task_end|>DELEGATE y") == "DELEGATE x"
    assert strip_template_end_tokens("<|deploy|>Austin") == ""
    # Stray incomplete opener immediately before a cut marker is debris.
    assert strip_template_end_tokens("<|<|task_end|>") == ""
    assert strip_template_end_tokens("foo<|<|task_end|>bar") == "foo"
    assert strip_template_end_tokens("foo</<|task_end|>bar") == "foo"
    assert strip_trailing_end_tokens("[call]<|<|task_end|>") == "[call]"
    # Leading wrappers are trimmed before the cut by provider hygiene.
    assert clean_local_output("<|deploy|>Austin") == "Austin"
    assert clean_local_output("<|assistant|>Paris<|task_end|>Paris") == "Paris"
    assert clean_local_output("  <|assistant|>  Paris<|task_end|>Paris") == "Paris"
    assert clean_local_output("<|<|task_end|>") == ""
    assert clean_local_output("DELEGATE x<|task_end|>DELEGATE y") == "DELEGATE x"
    assert clean_local_output("Plan<|task|>Create a map<|deploy|></assistant>") == "Plan Create a map"


def test_clean_local_output_preserves_unclosed_bare_trailing_openers() -> None:
    """Provider hygiene keeps an unclosed `<|`/`</` tail (router may trim)."""
    from outfall.contracts.worker_protocol import clean_local_output

    for raw in ("hello <|", "hello </", "keep <|notag"):
        assert clean_local_output(raw) == raw, raw


def test_strip_template_end_tokens_drops_next_turn_text_after_the_marker() -> None:
    from outfall.contracts.worker_protocol import strip_template_end_tokens

    # Measured 2026-12-22 (llama.cpp b11724, Granite-4.2-8B, 8 GB M4000).
    assert strip_template_end_tokens("pong</|assistant|>") == "pong"
    assert strip_template_end_tokens("4</response>") == "4"
    assert strip_template_end_tokens("96</|assistant|>  What is 12 * 8?") == "96"
    assert (
        strip_template_end_tokens("hat, mat, sat. </response>  Now you are the local worker")
        == "hat, mat, sat. "
    )


def test_strip_template_end_tokens_leaves_ordinary_text_unchanged() -> None:
    from outfall.contracts.worker_protocol import strip_template_end_tokens

    for text in ("", None, "a < b and 2 < 3", "</assistant|>", "<|im_end", "x</RESPONSE>", "< response >"):
        assert strip_template_end_tokens(text) == (text or "")


def test_template_end_token_filter_matches_strip_for_every_split() -> None:
    from outfall.contracts.worker_protocol import (
        TEMPLATE_END_TOKENS,
        TemplateEndTokenFilter,
        strip_template_end_tokens,
    )

    for token in TEMPLATE_END_TOKENS:
        for full in (f"pong{token}", f"{token}tail", f"a{token}b", "no token here < y"):
            expected = strip_template_end_tokens(full)
            for split in range(len(full) + 1):
                f = TemplateEndTokenFilter()
                out = f.feed(full[:split]) + f.feed(full[split:])
                out += f.flush()
                assert out == expected, (token, full, split)
            # character-by-character also never leaks
            f = TemplateEndTokenFilter()
            chars = "".join(f.feed(ch) for ch in full) + f.flush()
            assert chars == expected, (token, full)


def test_end_token_filter_is_linear_on_held_pipe_debris() -> None:
    """Char-fed `<|`/`<|a` debris must scale linearly, not quadratically."""
    from outfall.contracts.worker_protocol import (
        TemplateEndTokenFilter,
        strip_template_end_tokens,
    )

    def run(pattern: str, n: int) -> float:
        raw = pattern * n
        filter_ = TemplateEndTokenFilter()
        emitted: list[str] = []
        start = time.perf_counter()
        for ch in raw:
            emitted.append(filter_.feed(ch))
        emitted.append(filter_.flush())
        elapsed = time.perf_counter() - start
        assert "".join(emitted) == strip_template_end_tokens(raw)
        return elapsed

    for pattern in ("<|", "<|a"):
        small = run(pattern, 1024)
        large = run(pattern, 4096)
        assert large < 0.5, (pattern, small, large)
        assert large <= max(small * 10, 0.15), (pattern, small, large)


def test_template_end_token_filter_emits_nothing_after_the_end_token() -> None:
    from outfall.contracts.worker_protocol import TemplateEndTokenFilter

    f = TemplateEndTokenFilter()
    emitted = []
    for chunk in ("po", "ng</|assi", "stant|>", "junk", " more"):
        emitted.append(f.feed(chunk))
    emitted.append(f.flush())
    assert "".join(emitted) == "pong"
    for piece in emitted:
        assert "|>" not in piece and "junk" not in piece


def test_pipe_less_assistant_end_token_is_stripped() -> None:
    from outfall.contracts.worker_protocol import TEMPLATE_END_TOKENS, strip_template_end_tokens

    assert "</assistant>" in TEMPLATE_END_TOKENS
    assert strip_template_end_tokens("pong</assistant>") == "pong"
    assert strip_template_end_tokens("4</assistant> next") == "4"


def test_strip_template_tokens_removes_measured_control_tags_and_joins_words() -> None:
    from outfall.contracts.worker_protocol import strip_template_tokens

    tags = (
        "<|task|>",
        "<|task_end|>",
        "<|start|>",
        "<|assistant|>",
        "<|user|>",
        "<|system|>",
        "<|deploy|>",
        "<|end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "</assistant>",
        "<|custom_tag|>",
        "<|some tag-1|>",
    )
    for tag in tags:
        assert strip_template_tokens(f"hello{tag}world") == "hello world", tag
        assert strip_template_tokens(f"pre {tag} post") == "pre post", tag
        assert strip_template_tokens(f"{tag}answer") == "answer", tag
        assert strip_template_tokens(tag) == "", tag

    # H01/H02/H04: a template token glued to DELEGATE became prose.
    assert (
        strip_template_tokens("DELEGATE<|task|>Create a concise plan<|end|>")
        == "DELEGATE Create a concise plan"
    )
    assert strip_template_tokens("DELEGATE<|task|>Design a data model") == "DELEGATE Design a data model"
    assert strip_template_tokens("<|deploy|>") == ""
    assert strip_template_tokens("  <|task|>  hello  <|end|>  ") == "hello"
    assert strip_template_tokens("a<|task|><|task|>b") == "a b"
    assert strip_template_tokens("Reasoning</think>Final") == "Reasoning Final"


def test_strip_template_tokens_preserves_code_operators_and_ordinary_angle_text() -> None:
    from outfall.contracts.worker_protocol import strip_template_tokens

    for text in (
        "",
        None,
        "a < b and 2 < 3",
        "if a<=b and c>=d: return a->b",
        "x = '<div>' + '</div>'",
        "foo<bar>baz",
        "map<string, int> m; // </assistant|> is not a tag",
        "keep <|notag",
    ):
        assert strip_template_tokens(text) == (text or ""), text


def test_strip_template_tokens_is_linear_on_unclosed_tags() -> None:
    from outfall.contracts.worker_protocol import strip_template_tokens

    huge = "<|" + "a" * 5000
    assert strip_template_tokens(huge) == huge
    assert strip_template_tokens("<|task|>" * 500) == ""


def test_template_token_filter_matches_strip_template_tokens_for_every_split() -> None:
    from outfall.contracts.worker_protocol import TemplateTokenFilter, strip_template_tokens

    samples = (
        "DELEGATE<|task|>Create a plan<|end|>",
        "hello <|task|> world",
        "  <|task|>  hello  <|end|>  ",
        "a < b and 2 < 3",
        "<|task|>line1\nline2<|end|>",
        "<|deploy|>",
        "keep <|notag",
    )
    for full in samples:
        expected = strip_template_tokens(full)
        for split in range(len(full) + 1):
            f = TemplateTokenFilter()
            out = f.feed(full[:split]) + f.feed(full[split:])
            out += f.flush()
            assert out == expected, (full, split, out, expected)
        f = TemplateTokenFilter()
        chars = "".join(f.feed(ch) for ch in full) + f.flush()
        assert chars == expected, (full, chars, expected)


def test_strip_trailing_end_tokens_only_trims_the_tail() -> None:
    from outfall.contracts.worker_protocol import strip_trailing_end_tokens

    assert strip_trailing_end_tokens(None) == ""
    assert strip_trailing_end_tokens("pong</assistant>") == "pong"
    assert strip_trailing_end_tokens("a</assistant>b<|end|> \n") == "a</assistant>b"
    payload = '[{"name": "write", "arguments": {"content": "x</assistant>"}}]'
    assert strip_trailing_end_tokens(payload) == payload
    assert strip_trailing_end_tokens(payload + "</assistant>") == payload


def test_parser_keeps_call_payload_containing_an_end_token() -> None:
    payload = (
        '[{"name": "write", "arguments": {"path": "a.txt", '
        '"content": "x</assistant>y<|task|>z"}}]'
    )
    reply = parse_worker_reply(payload, WRITE_TOOL)
    assert reply.kind == "tool_calls"
    assert json.loads(reply.tool_calls[0]["function"]["arguments"]) == {
        "path": "a.txt",
        "content": "x</assistant>y<|task|>z",
    }
    tagged = parse_worker_reply(
        f"<|tool_call|>{payload}<|/tool_call|></assistant>", WRITE_TOOL
    )
    assert tagged.kind == "tool_calls"
    assert json.loads(tagged.tool_calls[0]["function"]["arguments"])["content"] == (
        "x</assistant>y<|task|>z"
    )


def test_strip_template_tokens_keeps_angle_heavy_text_and_streams_identically() -> None:
    from outfall.contracts.worker_protocol import TemplateTokenFilter, strip_template_tokens

    text = "<x " * 2000 + "a < b <|notag"
    expected = strip_template_tokens(text)
    assert expected == text
    f = TemplateTokenFilter()
    out = "".join(f.feed(text[i : i + 7]) for i in range(0, len(text), 7)) + f.flush()
    assert out == expected


def test_content_word_tags_html_and_inline_s_survive_hygiene() -> None:
    """Legitimate XML/HTML/code is not template debris (P2-1)."""
    from outfall.contracts.worker_protocol import (
        strip_template_end_tokens,
        strip_template_tokens,
    )

    for text in (
        "HTML <s>old</s> new",
        "XML: <task>do it</task> done",
        "Use <user>Alice</user> ok",
        "Keep <system>linux</system> here",
        "<deploy>prod</deploy> and <start>go</start> then <end>stop</end>",
        "<response>a start tag stays",
    ):
        assert strip_template_end_tokens(text) == text, text
        assert strip_template_tokens(text) == text, text
    # Trailing `</s>` still ends the turn; inline `</s>` does not.
    assert strip_template_end_tokens("HTML <s>old</s>") == "HTML <s>old"
    assert strip_template_end_tokens("answer</s>") == "answer"


def test_end_token_filter_handles_inline_html_close_identically_for_every_split() -> None:
    from outfall.contracts.worker_protocol import (
        TemplateEndTokenFilter,
        strip_template_end_tokens,
    )

    for full in (
        "HTML <s>old</s> new",
        "HTML <s>old</s>",
        "a</s> ",
        "a</s> b",
        "</s>tail",
    ):
        expected = strip_template_end_tokens(full)
        for split in range(len(full) + 1):
            f = TemplateEndTokenFilter()
            out = f.feed(full[:split]) + f.feed(full[split:]) + f.flush()
            assert out == expected, (full, split, out, expected)
        f = TemplateEndTokenFilter()
        chars = "".join(f.feed(ch) for ch in full) + f.flush()
        assert chars == expected, (full, chars, expected)


async def test_file_hygiene_stream_filter_matches_non_stream_for_every_split() -> None:
    """FilteredTokenCallback split invariance across terminal/tag/debris shapes."""
    from outfall.contracts.worker_protocol import clean_local_output
    from outfall.providers.local.base import FilteredTokenCallback

    samples = (
        "Paris<|task_end|>Paris",
        "<|assistant|>Paris<|task_end|>Paris",
        "<|<|task_end|>",
        "foo</<|task_end|>bar",
        "Please send me the invoice by Friday.<|<|task_end|>\n\n<|start|>junk",
        "DELEGATE <task><|task_end|>DELEGATE <task>",
        "Plan<|task|>Create a map<|deploy|></assistant>",
        "HTML <s>old</s> new",
        "answer</s>",
        "a</s> b",
        "</s>tail",
        "   <|assistant|>   Paris<|task_end|>tail",
        "foo<|<|task_end|>bar",
        "<|<|<|task_end|>",
        "hello <|",
        "hello </",
        "keep <|notag",
    )
    for raw in samples:
        expected = clean_local_output(raw)
        for split in range(len(raw) + 1):
            seen: list[str] = []
            callback = FilteredTokenCallback(seen.append)
            await callback.feed(raw[:split])
            await callback.feed(raw[split:])
            await callback.flush()
            assert "".join(seen) == expected, (raw, split, seen, expected)
        seen = []
        callback = FilteredTokenCallback(seen.append)
        for ch in raw:
            await callback.feed(ch)
        await callback.flush()
        assert "".join(seen) == expected, (raw, seen, expected)


def test_generic_pipe_tokens_allow_a_closing_slash_and_stream_identically() -> None:
    """P3: `<|/assistant|>` is the same `<|...|>` control-token family."""
    from outfall.contracts.worker_protocol import TemplateTokenFilter, strip_template_tokens

    for raw, expected in (
        ("a<|/assistant|>b", "a b"),
        ("pong<|/assistant|>", "pong"),
        ("x<|/tool_call|>y", "x y"),
    ):
        assert strip_template_tokens(raw) == expected, raw
        for split in range(len(raw) + 1):
            f = TemplateTokenFilter()
            out = f.feed(raw[:split]) + f.feed(raw[split:]) + f.flush()
            assert out == expected, (raw, split, out)


def test_parser_keeps_wrapped_serialized_call_with_embedded_end_token() -> None:
    """P2-3: edge wrapper/end markers are trimmed, never inner string content."""
    from outfall.contracts.worker_protocol import parse_worker_reply

    payload = (
        '[{"name": "write", "arguments": {"path": "a.txt", '
        '"content": "before </assistant> after"}}]'
    )
    for text in (
        f"<|assistant|>{payload}<|end|>",
        f"<|assistant|>{payload}",
        f"{payload}<|end|>",
        f"```json\n{payload}\n```",
        f"<|assistant|>```json\n{payload}\n```<|end|>",
    ):
        reply = parse_worker_reply(text, WRITE_TOOL)
        assert reply.kind == "tool_calls", text
        assert json.loads(reply.tool_calls[0]["function"]["arguments"])["content"] == (
            "before </assistant> after"
        )
