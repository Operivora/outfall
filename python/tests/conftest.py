"""Hermetic defaults for the generated worker dataset.

`tools/data/worker_identity.jsonl` is generated and gitignored, so a clean
checkout (CI) does not have it. Tests that score rows must not depend on a file
that was never committed: when it is absent, build it once into a temp dir and
point the evaluator at that instead.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


@pytest.fixture(autouse=True)
def hermetic_worker_runtime(monkeypatch, tmp_path_factory):  # noqa: ANN001, ANN201
    """Never pick up the developer's installed llama.cpp runtime in tests.

    A real `outfall init` leaves a cached runtime in `~/.outfall/runtime`.
    Tests that expect no binary (or that adopt a given one) must not see it, or
    they pass on a clean CI box and fail on a machine that has run the product.
    """
    monkeypatch.setenv("OUTFALL_RUNTIME_DIR", str(tmp_path_factory.mktemp("runtime")))


@pytest.fixture(autouse=True)
def hermetic_worker_dataset(monkeypatch, tmp_path_factory):  # noqa: ANN001, ANN201
    from rewrite_dataset import evaluate

    if evaluate.DEFAULT_DATASET.exists():
        return
    from rewrite_dataset import build

    path = tmp_path_factory.mktemp("dataset") / "worker_identity.jsonl"
    build.write_jsonl(build.generate(4), path)
    monkeypatch.setattr(evaluate, "DEFAULT_DATASET", path)
