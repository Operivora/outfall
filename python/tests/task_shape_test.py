"""Task shape classification — conservative hard-task heuristics, pure and local."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from outfall.core.task_shape import TaskShape, classify_task, looks_complex


@pytest.mark.parametrize(
    ("task", "kind"),
    [
        ("Build a Next.js app with 3D animated numbers", "build"),
        ("Implement a REST API service with authentication and pagination", "build"),
        ("Design a caching strategy for a high-traffic API", "architecture"),
        ("Architect a multi-tenant billing platform with audit trails", "architecture"),
        ("Plan the migration of our monolith to microservices", "architecture"),
        ("Refactor this module to remove global state and add tests", "architecture"),
        ("Debug why this Python traceback fails when the list is empty", "debug"),
        ("Fix the crash in the worker process before the next deploy", "debug"),
        ("Find the root cause of the crash in the worker process", "debug"),
        ("Why does the parser exception happen on empty input?", "debug"),
        ("Research and compare the best message queues for a Python service", "research"),
        ("Evaluate the trade-offs between Postgres and SQLite for this service", "research"),
        ("Analyse these benchmark numbers and recommend an option", "research"),
        ("Write a 2000 word article about distributed systems and consistency", "long_form"),
        ("Generate a complete user manual for the CLI tool", "long_form"),
        ("Draft a specification document for the new authentication flow", "long_form"),
        ("Prove that the algorithm runs in O(n log n) time and derive its complexity", "reasoning"),
        ("Optimize this dynamic programming solution for the shortest path", "reasoning"),
    ],
)
def test_hard_shapes_are_recognized(task: str, kind: str) -> None:
    shape = classify_task(task)
    assert shape.complex is True
    assert kind in shape.kinds
    assert looks_complex(task) is True


def test_multiple_shapes_can_apply() -> None:
    shape = classify_task("Design a microservice architecture for my app")
    assert shape.complex is True
    assert "architecture" in shape.kinds
    assert "build" in shape.kinds


@pytest.mark.parametrize(
    "task",
    [
        "What is the capital of France?",
        "write a function that adds two numbers",
        "hi",
        "Hello, how are you?",
        "what is 17 * 24?",
        "2 + 2 = ?",
        "Rewrite this sentence: the cat sat on the mat.",
        "Can you convert 5 km to miles?",
        "Who wrote Hamlet?",
        "What is the latest version of Python?",
        "Explain how a car engine works.",
        "Design a logo for my coffee shop.",
        "Fix the typo in this sentence.",
        "What does this error mean in JavaScript?",
        "What does this exception mean in Python?",
        "Write a shopping list for dinner.",
        "prove it",
        "debug it",
    ],
)
def test_everyday_requests_are_not_complex(task: str) -> None:
    shape = classify_task(task)
    assert shape.complex is False
    assert shape.kinds == ()
    assert looks_complex(task) is False


def test_short_requests_are_never_complex() -> None:
    assert classify_task("").complex is False
    assert classify_task("   ").complex is False
    assert classify_task("debug the crash").complex is False


def test_shape_is_a_frozen_dataclass_with_tuple_kinds() -> None:
    shape = TaskShape(complex=True, kinds=("debug",))
    assert shape.kinds == ("debug",)
    with pytest.raises(FrozenInstanceError):
        shape.complex = False  # type: ignore[misc]
