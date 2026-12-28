"""Generic `outfall connect --list` surface (BE-H2) + CLI help."""

from __future__ import annotations

import io
from contextlib import redirect_stdout

from outfall.cli import main
from outfall.gateway.onboarding import base_paths, base_urls, connect_lines


def _run(argv: list[str]) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        main(argv)
    return buf.getvalue()


def test_connect_lines_use_one_base_url_definition_and_no_secret() -> None:
    lines = connect_lines("http://127.0.0.1:9090/")
    text = "\n".join(lines)
    urls = base_urls("http://127.0.0.1:9090/")
    assert urls["openai"] == "http://127.0.0.1:9090/v1"
    assert urls["anthropic"] == "http://127.0.0.1:9090"
    assert "http://127.0.0.1:9090/v1" in text
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:9090" in text
    assert "OPENAI_BASE_URL=http://127.0.0.1:9090/v1" in text
    assert "wire_api = responses" in text
    assert "router" in text and "guide" in text and "local" in text
    assert "OPENAI_API_KEY=<gateway-key>" in text
    assert "ANTHROPIC_API_KEY=<gateway-key>" in text
    assert "sk-" not in text
    assert "Bearer <gateway-key>" in text


def test_connect_list_cli_prints_generic_info_without_config() -> None:
    out = _run(["connect", "--list"])
    assert "gateway base:" in out
    assert "OPENAI_BASE_URL=http://127.0.0.1:8787/v1" in out
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:8787" in out
    assert "router" in out and "guide" in out and "local" in out
    assert "sk-" not in out


def test_connect_list_accepts_url_override() -> None:
    out = _run(["connect", "--list", "--url", "http://127.0.0.1:9999"])
    assert "OPENAI_BASE_URL=http://127.0.0.1:9999/v1" in out
    assert "ANTHROPIC_BASE_URL=http://127.0.0.1:9999" in out


def test_connect_help_mentions_list_and_pi_optional() -> None:
    out = _run(["connect", "--help"])
    assert "connect --list" in out
    assert "connect pi" in out
    assert "optional" in out.lower()


def test_base_paths_are_derived_from_base_urls() -> None:
    assert base_paths() == {"gateway": "", "openai": "/v1", "anthropic": ""}


def test_global_help_lists_connect_list_and_knowledge() -> None:
    out = _run(["help"])
    assert "connect --list" in out
    assert "knowledge <verb>" in out
