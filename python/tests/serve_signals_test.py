"""Regression: `outfall serve` must not crash on Windows at signal registration.

Windows' default Proactor event loop raises ``NotImplementedError`` from
``loop.add_signal_handler``. That call used to be unconditional in
``cli/serve.main``, so the gateway printed its banner and exited 1 without
serving. ``install_stop_signals`` falls back to ``signal.signal`` (main thread)
and tolerates a platform that refuses it too.
"""

from __future__ import annotations

import signal
from typing import Any

from outfall.cli import serve


class _LoopNoAddSignalHandler:
    """A loop whose add_signal_handler raises like the Windows Proactor loop."""

    def __init__(self) -> None:
        self.scheduled: list[Any] = []

    def add_signal_handler(self, sig: int, handler: Any) -> None:
        raise NotImplementedError

    def call_soon_threadsafe(self, callback: Any) -> None:
        self.scheduled.append(callback)
        callback()


class _LoopWithAddSignalHandler:
    def __init__(self) -> None:
        self.handlers: dict[int, Any] = {}

    def add_signal_handler(self, sig: int, handler: Any) -> None:
        self.handlers[sig] = handler

    def call_soon_threadsafe(self, callback: Any) -> None:
        callback()


def test_not_implemented_falls_back_to_signal_signal(monkeypatch: Any) -> None:
    seen: list[str] = []
    registered: dict[int, Any] = {}

    def fake_signal(sig: int, handler: Any) -> Any:
        registered[sig] = handler
        return signal.SIG_DFL

    monkeypatch.setattr(signal, "signal", fake_signal)
    loop = _LoopNoAddSignalHandler()
    serve.install_stop_signals(loop, seen.append)

    assert set(registered) == {signal.SIGINT, signal.SIGTERM}
    # The fallback handler must hop back onto the loop and call on_signal.
    registered[signal.SIGINT](signal.SIGINT, None)
    assert seen == ["SIGINT"]
    registered[signal.SIGTERM](signal.SIGTERM, None)
    assert seen == ["SIGINT", "SIGTERM"]


def test_supported_loop_uses_add_signal_handler(monkeypatch: Any) -> None:
    seen: list[str] = []
    loop = _LoopWithAddSignalHandler()

    def forbid_signal(*_args: Any) -> Any:
        raise AssertionError("signal.signal must not be used when the loop supports it")

    monkeypatch.setattr(signal, "signal", forbid_signal)
    serve.install_stop_signals(loop, seen.append)

    assert set(loop.handlers) == {signal.SIGINT, signal.SIGTERM}
    loop.handlers[signal.SIGTERM]()
    assert seen == ["SIGTERM"]


def test_refused_signal_signal_is_tolerated(monkeypatch: Any) -> None:
    """Not the main thread / platform refusal: no raise, serve keeps running."""
    loop = _LoopNoAddSignalHandler()

    def refuse(*_args: Any) -> Any:
        raise ValueError("signal only works in main thread of the main interpreter")

    monkeypatch.setattr(signal, "signal", refuse)
    serve.install_stop_signals(loop, lambda _name: None)  # must not raise


def test_serve_main_does_not_call_loop_add_signal_handler_directly() -> None:
    """The old unconditional call is gone; registration goes through the helper."""
    import inspect

    source = inspect.getsource(serve.main)
    assert "loop.add_signal_handler(" not in source
    assert "install_stop_signals(" in source
