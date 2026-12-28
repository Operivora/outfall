"""Remote model profiles: router-side fit ordering, with no prompt tokens."""

from __future__ import annotations

from outfall.providers.model_profiles import profile_for, rank_models, score_model


def test_unknown_model_scores_zero_and_keeps_configured_order() -> None:
    assert score_model("not/a-model", "fix this code") == 0
    models = ["unknown/a", "unknown/b", "unknown/c"]
    assert rank_models(models, "anything at all") == models


def test_a_code_task_prefers_the_code_model() -> None:
    ranked = rank_models(
        ["nvidia/nemotron-3.5-super-vl:free", "cohere/north-mini-code:free"],
        "fix this TypeScript component and its tests",
    )
    assert ranked[0] == "cohere/north-mini-code:free"


def test_a_writing_task_prefers_the_writing_model() -> None:
    ranked = rank_models(
        ["cohere/north-mini-code:free", "meta-llama/llama-3.3-70b-instruct"],
        "write a product article for the front page",
    )
    assert ranked[0] == "meta-llama/llama-3.3-70b-instruct"


def test_a_profile_is_two_short_lists() -> None:
    profile = profile_for("cohere/north-mini-code:free")
    assert profile is not None
    assert "cod" in profile.strengths
    assert set(profile.to_dict()) == {"strengths", "weaknesses"}


SUBQ_MODELS = ("subq-savant-1.5", "subq-savant-1.4", "subq-savant-latest")


def test_subq_savant_profiles_cover_hard_task_stems() -> None:
    expected = (
        "reason",
        "plan",
        "design",
        "architect",
        "migrat",
        "refactor",
        "debug",
        "analys",
        "cod",
        "research",
        "test",
        "document",
    )
    for model in SUBQ_MODELS:
        profile = profile_for(model)
        assert profile is not None, model
        for stem in expected:
            assert stem in profile.strengths, (model, stem)
        assert profile.weaknesses == ("latency", "cheap")


def test_subq_orders_above_unrelated_models_for_hard_tasks() -> None:
    task = (
        "Debug the migration, refactor the code and design tests for the "
        "service architecture"
    )
    assert score_model("subq-savant-1.5", task) > 0
    assert score_model("unknown/model", task) == 0
    assert rank_models(["unknown/model", "subq-savant-1.5"], task)[0] == "subq-savant-1.5"

    ranked = rank_models(
        ["cohere/north-mini-code:free", "subq-savant-1.5"],
        "Design a migration and refactor the code for the service",
    )
    assert ranked[0] == "subq-savant-1.5"


def test_subq_ties_keep_configured_order() -> None:
    task = "Design and migrate a service"
    configured = list(SUBQ_MODELS)
    scores = {score_model(m, task) for m in configured}
    assert len(scores) == 1  # identical profiles tie
    assert rank_models(configured, task) == configured
    reversed_order = list(reversed(configured))
    assert rank_models(reversed_order, task) == reversed_order
