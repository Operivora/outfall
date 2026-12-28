"""Port of `test/decision.test.ts`."""

import time

import pytest

from outfall.core.decision import (
    clean_worker_output,
    extract_delegate_reason,
    has_ask_signal,
    has_delegate_signal,
    is_refusal_or_instruction,
    normalise_worker_text,
    parse_ask,
    should_delegate,
    strip_control_tokens,
)


def test_detects_delegate_signal() -> None:
    assert has_delegate_signal("DELEGATE complex architecture task") is True
    assert has_delegate_signal("Some text\nDELEGATE needs a full refactor\nmore text") is True


def test_extracts_the_reason() -> None:
    assert (
        extract_delegate_reason("DELEGATE design a microservice architecture") == "design a microservice architecture"
    )


def test_does_not_false_positive_on_normal_answers() -> None:
    assert has_delegate_signal("2 + 2 is 4") is False
    assert has_delegate_signal("The delegation protocol is a contract") is False


def test_flags_refusals_and_instruction_style_answers() -> None:
    assert is_refusal_or_instruction("I can't access your machine.") is True
    assert is_refusal_or_instruction("I'm just an AI, I can't do that.") is True
    assert is_refusal_or_instruction("As an assistant I have no tools") is True
    # Instructional answers are legitimate worker output, not a delegate signal.
    assert is_refusal_or_instruction("Here's how you can do it yourself:") is False
    assert is_refusal_or_instruction("Step 1: install npm") is False
    assert is_refusal_or_instruction("```bash\nnpm install\n```") is False


def test_does_not_flag_plain_answers_as_refusals() -> None:
    assert is_refusal_or_instruction("The capital of France is Paris.") is False
    assert is_refusal_or_instruction("I can see why you'd ask.") is False


@pytest.mark.parametrize(
    "text",
    [
        "I'm not sure how to do that.",
        "I am not sure about the right approach.",
        "I don't know which file to change.",
        "I do not know how to proceed.",
        "I'm unable to access the database.",
        "I am unable to run that command.",
        "Cannot determine the cause from this log.",
        "I can't determine which file failed.",
        "I have no way to verify that.",
        "I can't do that.",
    ],
)
def test_uncertainty_and_refusal_markers_are_flagged(text: str) -> None:
    assert is_refusal_or_instruction(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "The function returns 3.",
        "The function returns 3 because the loop adds one each time.",
        "Set the flag to true and retry.",
        "I'm sure the answer is 42.",
        "The database may be locked.",
        "Here is how to define the schema.",
    ],
)
def test_normal_technical_answers_are_not_flagged(text: str) -> None:
    assert is_refusal_or_instruction(text) is False


def test_should_delegate_combines_both_signals() -> None:
    assert should_delegate("DELEGATE big task") is True
    assert should_delegate("I'm just an AI, I can't do that.") is True
    assert should_delegate("Answer: 42") is False


def test_strips_delegate_control_tokens() -> None:
    assert strip_control_tokens("DELEGATE big task\n\nHere is the rest") == "Here is the rest"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("DELEGATE needs full refactor", "needs full refactor"),
        ("prefix\nDELEGATE research the topic", "research the topic"),
    ],
)
def test_extract_reason_variants(text: str, reason: str) -> None:
    assert extract_delegate_reason(text) == reason


def test_extract_reason_default() -> None:
    assert extract_delegate_reason("no signal here") == "complex task"


# ---------------------------------------------------------------------------
# Template-token tolerance + display hygiene (handoff 2026-12-26)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("DELEGATE<|task|>Create a 90-day repositioning plan", "Create a 90-day repositioning plan"),
        ("DELEGATE: <|task|>brief the specialist", "brief the specialist"),
        ("DELEGATE</task>>brief the specialist", "brief the specialist"),
        ("DELEGATE<|task|>brief the specialist</task>", "brief the specialist"),
        ("<|assistant|>DELEGATE<|task|>brief the specialist", "brief the specialist"),
        ("delegate<|task|>brief the specialist", "brief the specialist"),
    ],
)
def test_delegate_reason_tolerates_template_tags_and_separators(text: str, reason: str) -> None:
    assert has_delegate_signal(text) is True
    assert extract_delegate_reason(text) == reason
    assert "<|" not in extract_delegate_reason(text)
    assert "</" not in extract_delegate_reason(text)


def test_repeated_delegate_segment_keeps_the_first_clean_brief() -> None:
    brief = "Create a concise one-page Go-to-Market Plan for a premium dog-walking subscription."
    raw = (
        f"DELEGATE<|task|>{brief}\n</task>>\n<\u002fthink>\n"
        f"DELEGATE<|task|>{brief}\n</task>"
    )
    assert has_delegate_signal(raw) is True
    assert extract_delegate_reason(raw) == brief
    assert strip_control_tokens(raw) == ""

    same_line = f"DELEGATE<|task|>{brief}</task>> DELEGATE<|task|>{brief}"
    assert extract_delegate_reason(same_line) == brief
    # A lowercase repeated segment after a closing token is still an echo.
    lower = f"DELEGATE<|task|>{brief}</task>> delegate<|task|>{brief}"
    assert extract_delegate_reason(lower) == brief


def test_a_brief_that_mentions_delegate_is_not_truncated() -> None:
    """Only a tag-delimited repeated segment is echo; prose keeps the word."""
    for text, reason in (
        (
            "DELEGATE write a note on how to delegate work to a team",
            "write a note on how to delegate work to a team",
        ),
        (
            "DELEGATE Explain the DELEGATE protocol to a new operator",
            "Explain the DELEGATE protocol to a new operator",
        ),
    ):
        assert extract_delegate_reason(text) == reason


def test_spaced_pipe_tags_are_separators_and_not_reason_text() -> None:
    assert extract_delegate_reason("DELEGATE<| task_end |>brief the specialist") == "brief the specialist"
    assert has_delegate_signal("DELEGATE<| task_end |>") is True
    assert extract_delegate_reason("DELEGATE<| task_end |>") == ""


def test_bare_delegate_with_or_without_tags_stays_empty() -> None:
    for raw in ("DELEGATE", "delegate:", "  DELEGATE  ", "DELEGATE<|task|>", "DELEGATE<|task|></task>"):
        assert has_delegate_signal(raw) is True
        assert extract_delegate_reason(raw) == ""
        assert strip_control_tokens(raw) == ""


def test_template_tokens_do_not_break_casing_or_ask_parsing() -> None:
    assert extract_delegate_reason("delegate: rewrite the cache layer") == "rewrite the cache layer"
    ask = 'ASK {"goal":"find the config","tools":["read_file"],"attempt":null,"errorClass":null}'
    tagged = "<|assistant|>" + ask
    assert has_ask_signal(tagged) is True
    parsed = parse_ask(tagged)
    assert parsed is not None and parsed.ok
    assert parsed.payload is not None and parsed.payload["goal"] == "find the config"
    assert has_delegate_signal("The delegation protocol is a contract") is False
    assert has_delegate_signal("delegate() is a function in this module") is False


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("pong</assistant>", "pong"),
        ("4</response>", "4"),
        ("<|assistant|>hello<|end|>junk", "hello"),
        ("<|deploy|>", ""),
        (
            "Please send me the invoice by Friday.<|<|task_end|>\n\n<|start|>junk",
            "Please send me the invoice by Friday.",
        ),
        ("How do I list files?<|task_end|><|start|><|assistant|>How do I list files?", "How do I list files?"),
        ("Reasoning" + "</think>" + "Final answer", "Reasoning Final answer"),
        ("plain answer with a < b", "plain answer with a < b"),
    ],
)
def test_clean_worker_output_strips_template_tokens_and_tail_echo(raw: str, clean: str) -> None:
    assert clean_worker_output(raw) == clean
    normalised = normalise_worker_text(raw)
    assert "<|" not in normalised
    assert "</" not in normalised
    assert " R" not in normalised


@pytest.mark.parametrize(
    "text",
    [
        "XML: <task>do it</task> done",
        "Use <user>Alice</user> ok",
        "<system>rules</system> <deploy>prod</deploy>",
        "<start>a</start><end>b</end>",
        "plain <response> start",
        "HTML <s>old</s> new",
        "One</s>Two",
        'Write `<div class="card">` and <b>bold</b> text',
    ],
)
def test_legitimate_xml_html_and_code_tags_are_preserved(text: str) -> None:
    """Content-word tags are not chat-template tokens and must survive intact."""
    assert normalise_worker_text(text) == text
    assert clean_worker_output(text) == text


def test_template_turn_markers_and_pipe_forms_are_still_stripped() -> None:
    assert normalise_worker_text("a<|/assistant|>b") == "a b"
    assert clean_worker_output("pong</assistant>") == "pong"
    assert clean_worker_output("4</response>") == "4"
    assert normalise_worker_text("<assistant>hi") == "hi"
    assert clean_worker_output("<|assistant|>hello<|task_end|>junk") == "hello"


def test_template_scan_is_linear_on_pathological_prefixes() -> None:
    """A pathological run of `<|` must be scanned once, not backtracked.

    The old regex took seconds at ~32k chars (event-loop stall / local-output
    DoS). This budget is deliberately generous for an O(n) scan (milliseconds)
    while still catching a return to quadratic behaviour. An unclosed `<|` run
    is not a complete token: like the local provider, display preserves it
    verbatim instead of guessing it was debris.
    """
    pathological = "<|" * 16_384
    started = time.perf_counter()
    result = normalise_worker_text(pathological)
    clean = clean_worker_output(pathological)
    delegated = has_delegate_signal(pathological)
    elapsed = time.perf_counter() - started
    assert result == pathological
    assert clean == pathological
    assert delegated is False
    assert elapsed < 2.0, f"template scan looks super-linear: {elapsed:.2f}s for 32k chars"


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        # Conditional trailing `</s>`: a trailing marker ends the turn; inline is HTML.
        ("pong</s>", "pong"),
        ("pong</s>   ", "pong"),
        ("</s>hello", "</s>hello"),
        ("One</s>Two", "One</s>Two"),
        ("HTML <s>old</s> new", "HTML <s>old</s> new"),
        # A real pipe end token cuts at the first marker, and dangling debris goes.
        ("Paris<|task_end|>Paris", "Paris"),
        ("Paris<|deploy|>Paris", "Paris"),
        ("Paris<|<|task_end|>Paris", "Paris"),
        ("hello<|<|task_end|>", "hello"),
        ("x <|<|task_end|>", "x"),
        # `</s>` cut trims a dangling opener before it too.
        ("foo <|</s>", "foo"),
        ("foo</</s>", "foo"),
    ],
)
def test_display_hygiene_cuts_turn_markers_and_stray_pipe_debris(raw: str, clean: str) -> None:
    assert clean_worker_output(raw) == clean
    assert "<|" not in clean_worker_output(raw)


def test_router_display_matches_provider_on_unclosed_debris() -> None:
    """Unclosed non-token `<|` shapes are preserved, matching local hygiene."""
    from outfall.contracts.worker_protocol import clean_local_output, strip_template_tokens

    for raw in (
        "hello <|",
        "hello </",
        "hello<|",
        "hello</",
        "keep <|notag",
        "x<|notag",
        "keep <|notag|",
        "keep </|notag",
        "a<|b|c",
        "hello<|task_end|",
        "a<| notag",
        "keep <|notag<|and more",
        "<|a" * 64,
    ):
        assert clean_worker_output(raw) == strip_template_tokens(raw), raw
        assert clean_worker_output(raw) == clean_local_output(raw), raw
        assert normalise_worker_text(raw) == strip_template_tokens(raw), raw
    assert clean_worker_output("hello <|") == "hello <|"
    assert clean_worker_output("hello </") == "hello </"
    assert clean_local_output("hello <|") == "hello <|"


def test_router_display_and_provider_agree_on_cut_dangling_prefixes() -> None:
    """A dangling `<|`/`</` left by a removed turn-end cut is trimmed by both."""
    from outfall.contracts.worker_protocol import clean_local_output

    for raw in (
        "Paris<|task_end|>Paris",
        "Paris<|<|task_end|>Paris",
        "x <|<|task_end|>",
        "foo</<|task_end|>bar",
        "foo<| <|task_end|>bar",
        "foo</ <|task_end|>bar",
    ):
        assert clean_worker_output(raw) == clean_local_output(raw), raw
    assert clean_worker_output("foo</<|task_end|>bar") == "foo"


def test_unclosed_pipe_debris_is_preserved_and_linear() -> None:
    """`<|`/`</|` debris scans in one pass, matches the provider, stays linear."""
    from outfall.contracts.worker_protocol import strip_template_tokens

    for sample in ("<|a" * 16, "keep <|notag<|<|", "hello <|", "hello </"):
        assert normalise_worker_text(sample) == strip_template_tokens(sample), sample
        assert clean_worker_output(sample) == strip_template_tokens(sample), sample
    assert clean_worker_output("keep <|notag<|<|") == "keep <|notag<|<|"
    samples = (
        "<|a" * 20_000,
        "</|x<|y" * 10_000,
        "<|" * 20_000,
        "keep <|notag<|" * 5_000,
    )
    started = time.perf_counter()
    for sample in samples:
        normalise_worker_text(sample)
        clean_worker_output(sample)
    elapsed = time.perf_counter() - started
    assert elapsed < 2.0, f"unclosed pipe scan looks super-linear: {elapsed:.2f}s"


def test_clean_worker_output_uses_shared_turn_end_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Router display follows the shared `TURN_END_TOKENS` contract when it lands."""
    from outfall.contracts import worker_protocol

    monkeypatch.setattr(
        worker_protocol,
        "TURN_END_TOKENS",
        ("<|task_end|>", "<|deploy|>", "<custom_turn>", "</s>"),
        raising=False,
    )
    assert clean_worker_output("Paris<|task_end|>Paris") == "Paris"
    assert clean_worker_output("Paris<custom_turn>Paris") == "Paris"
    assert clean_worker_output("HTML <s>old</s> new") == "HTML <s>old</s> new"
    assert extract_delegate_reason("DELEGATE <slot><custom_turn>DELEGATE <slot>") == "<slot>"
    assert "<|" not in normalise_worker_text("a<|task_end|>b")
