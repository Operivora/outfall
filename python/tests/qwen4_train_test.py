"""Qwen4-35B-A3B training support, pinned hermetically (no torch, no GPU).

Covers the four things that can fail silently on the owned GPU:
* the hardware envelope (24/48/80GB modes, below 24GB and CPU refused);
* the native chat/tool encoder (labels only on the assistant target, tool calls
  rendered with name and JSON arguments, unvalidated rows refused);
* LoRA target discovery on Qwen4 MoE module names;
* staging both dataset files, with the native file optional.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from outfall.core import worker_train
from outfall.core.runners.hardware import HardwareProbe

_TOKEN_RE = re.compile(r"<\|[^|]+\|>|[^\s<]+|<")


class FakeTokenizer:
    """Deterministic stand-in: chat template + whitespace/marker tokenization."""

    eos_token = "<|im_end|>"

    def __init__(self, *, close_turn: bool = True) -> None:
        self.close_turn = close_turn
        self.vocab: dict[str, int] = {}
        self.pieces: list[str] = []

    def _id(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = len(self.pieces)
            self.pieces.append(piece)
        return self.vocab[piece]

    def __call__(self, text: str, add_special_tokens: bool = False) -> Any:
        assert add_special_tokens is False
        return SimpleNamespace(input_ids=[self._id(p) for p in _TOKEN_RE.findall(text)])

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.pieces[i] for i in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        assert tokenize is False
        parts = ["<|chat|>"]
        if tools:
            parts.append("<|tools|>" + json.dumps(tools, sort_keys=True) + "<|/tools|>")
        for message in messages:
            parts.append(f"<|{message['role']}|>")
            content = message.get("content") or ""
            if content:
                parts.append(str(content))
            for call in message.get("tool_calls") or []:
                parts.append("<|tool_call|>" + json.dumps(call, sort_keys=True) + "<|/tool_call|>")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        elif (
            messages
            and messages[-1].get("role") == "assistant"
            and self.close_turn
        ):
            parts.append("<|im_end|>")
        return " ".join(parts)

    def eos_id(self) -> int:
        return self._id(self.eos_token)


def _tool_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "qd_tool_call_0123456789abcdef",
        "kind": "tool_call",
        "split": "train",
        "seed_key": "qwen4-tool-seed",
        "messages": [{"role": "user", "content": "read a.txt please"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                },
            }
        ],
        "target": {
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": "a.txt"},
                    },
                }
            ],
        },
        "keep": [],
        "required_absent": [],
        "local_tokens": [],
        "tags": ["domain:code"],
        "source": "savant-1.4-free",
        "validated": True,
    }
    row.update(overrides)
    return row


def _text_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": "qd_answer_0123456789abcdef",
        "kind": "answer",
        "split": "train",
        "seed_key": "qwen4-text-seed",
        "messages": [{"role": "user", "content": "what is the capital of France?"}],
        "tools": [],
        "target": {"content": "Paris is the capital."},
        "keep": ["Paris"],
        "required_absent": [],
        "local_tokens": [],
        "tags": ["domain:research"],
        "source": "savant-1.4-free",
        "validated": True,
    }
    row.update(overrides)
    return row


def _probe(gpu_memory_gb: float, mem_gb: float) -> HardwareProbe:
    return HardwareProbe(
        gpu=True,
        gpu_name="Test GPU",
        gpu_memory_gb=gpu_memory_gb,
        cpu_cores=8,
        cuda_available=True,
        mem_gb=mem_gb,
    )


# ---------------------------------------------------------------------------
# Native encoder
# ---------------------------------------------------------------------------


def test_native_tool_call_row_supervises_only_the_target() -> None:
    tok = FakeTokenizer()
    encoded = worker_train.encode_native_row(_tool_row(), tok, 2048)
    ids = encoded["input_ids"]
    labels = encoded["labels"]
    assert len(ids) == len(labels)
    assert labels[0] == -100

    first = next(i for i, value in enumerate(labels) if value != -100)
    assert all(value == -100 for value in labels[:first])
    assert all(value != -100 for value in labels[first:])

    supervised = tok.decode(labels[first:])
    prompt = tok.decode(ids[:first])
    assert "read_file" in supervised
    assert "a.txt" in supervised
    assert "<|tool_call|>" in supervised
    assert "<|im_end|>" in supervised
    assert "read a.txt please" not in supervised
    assert "read a.txt please" in prompt


def test_native_compact_tool_call_shape_is_rendered_as_openai_call() -> None:
    tok = FakeTokenizer()
    row = _tool_row(
        target={
            "content": "",
            "tool_calls": [{"name": "read_file", "arguments": {"path": "a.txt"}}],
        }
    )
    encoded = worker_train.encode_native_row(row, tok, 2048)
    first = next(i for i, value in enumerate(encoded["labels"]) if value != -100)
    supervised = tok.decode(encoded["labels"][first:])
    assert "read_file" in supervised
    assert "a.txt" in supervised
    assert '"function"' in supervised
    assert '"arguments"' in supervised


def test_native_text_row_labels_only_the_assistant_reply() -> None:
    tok = FakeTokenizer()
    encoded = worker_train.encode_native_row(_text_row(), tok, 2048)
    first = next(i for i, value in enumerate(encoded["labels"]) if value != -100)
    supervised = tok.decode(encoded["labels"][first:])
    prompt = tok.decode(encoded["input_ids"][:first])
    assert "Paris is the capital." in supervised
    assert "what is the capital of France?" in prompt
    assert "what is the capital of France?" not in supervised
    assert supervised.count("<|im_end|>") == 1


def test_native_encoder_appends_eos_when_template_does_not_close_turn() -> None:
    tok = FakeTokenizer(close_turn=False)
    encoded = worker_train.encode_native_row(_text_row(), tok, 2048)
    assert encoded["input_ids"][-1] == tok.eos_id()
    assert tok.decode([encoded["input_ids"][-1]]) == "<|im_end|>"

    closed_tok = FakeTokenizer(close_turn=True)
    closed = worker_train.encode_native_row(_text_row(), closed_tok, 2048)
    assert closed["input_ids"].count(closed_tok.eos_id()) == 1


def test_native_encoder_refuses_a_prompt_that_fills_the_window() -> None:
    tok = FakeTokenizer()
    with pytest.raises(RuntimeError, match="nothing would be supervised"):
        worker_train.encode_native_row(_text_row(), tok, 4)


def test_native_encoder_refuses_an_unvalidated_row() -> None:
    tok = FakeTokenizer()
    for row in (
        _tool_row(validated=False),
        _text_row(validated="yes"),
        {k: v for k, v in _text_row().items() if k != "validated"},
    ):
        with pytest.raises(RuntimeError, match="not validated"):
            worker_train.encode_native_row(row, tok, 2048)


def test_load_native_rows_refuses_unvalidated_rows(tmp_path: Path) -> None:
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps(_text_row()) + "\n", encoding="utf-8")
    assert len(worker_train.load_native_rows(good)) == 1

    bad = tmp_path / "bad.jsonl"
    bad.write_text(
        json.dumps(_text_row(validated=False)) + "\n", encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="not validated"):
        worker_train.load_native_rows(bad)


# ---------------------------------------------------------------------------
# Plan: Qwen4-35B-A3B hardware envelope (ADR-009)
# ---------------------------------------------------------------------------


def test_no_35b_entry_in_the_automatic_ladder() -> None:
    assert all("35B" not in model for model, _, _ in worker_train.MODEL_LADDER)


def test_qwen4_plan_modes_follow_the_24_48_80gb_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_train, "_bf16_supported", lambda: True)
    monkeypatch.delenv("OUTFALL_BASE_MODEL", raising=False)
    monkeypatch.delenv("OUTFALL_DATASET_KIND", raising=False)

    monkeypatch.setattr(worker_train.hardware, "probe", lambda: _probe(24.0, 64.0))
    at_24 = worker_train.plan_model(base_override="Qwen/Qwen4-35B-A3B")
    assert at_24.supported is True
    assert at_24.device == "cuda"
    assert at_24.params_b >= 30.0
    assert at_24.load_in_4bit is True
    assert at_24.batch_size == 1
    assert at_24.gradient_checkpointing is True
    assert at_24.max_length == 1024
    assert at_24.dataset_kind == "native"
    assert "70GB" in " ".join(at_24.reasons + at_24.warnings)
    assert "native" in at_24.describe()

    monkeypatch.setattr(worker_train.hardware, "probe", lambda: _probe(48.0, 128.0))
    at_48 = worker_train.plan_model(base_override="Qwen/Qwen4-35B-A3B")
    assert at_48.supported is True
    assert at_48.load_in_4bit is True
    assert at_48.batch_size == 1
    assert at_48.max_length == 1024

    monkeypatch.setattr(worker_train.hardware, "probe", lambda: _probe(80.0, 256.0))
    at_80 = worker_train.plan_model(base_override="Qwen/Qwen4-35B-A3B")
    assert at_80.supported is True
    assert at_80.load_in_4bit is False
    assert at_80.dtype == "bfloat16"
    assert at_80.batch_size == 1
    assert at_80.dataset_kind == "native"


def test_qwen4_plan_below_24gb_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(worker_train.hardware, "probe", lambda: _probe(16.0, 64.0))
    monkeypatch.setattr(worker_train, "_bf16_supported", lambda: False)
    monkeypatch.delenv("OUTFALL_BASE_MODEL", raising=False)
    plan = worker_train.plan_model(base_override="Qwen/Qwen4-35B-A3B")
    assert plan.supported is False
    assert plan.unsupported_reason is not None
    assert "below 24 GB" in plan.unsupported_reason
    assert "35" in plan.unsupported_reason
    assert "NOT SUPPORTED" in plan.describe()
    with pytest.raises(RuntimeError, match="below 24 GB"):
        worker_train.train(plan, tmp_path, tmp_path)


def test_qwen4_plan_on_cpu_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        worker_train.hardware,
        "probe",
        lambda: HardwareProbe(gpu=False, cpu_cores=8, mem_gb=128.0),
    )
    monkeypatch.delenv("OUTFALL_BASE_MODEL", raising=False)
    plan = worker_train.plan_model(base_override="Qwen/Qwen4-35B-A3B")
    assert plan.device == "cpu"
    assert plan.supported is False
    assert plan.unsupported_reason is not None
    assert "CPU training is not supported" in plan.unsupported_reason
    with pytest.raises(RuntimeError, match="CPU training is not supported"):
        worker_train.train(plan, tmp_path, tmp_path)


def test_qwen4_local_moe_config_is_sized_and_auto_selects_native(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    model_dir = tmp_path / "mounted-35b-moe"
    model_dir.mkdir()
    config = {
        "hidden_size": 2048,
        "vocab_size": 151936,
        "num_hidden_layers": 56,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hidden_act": "silu",
        "num_experts": 128,
        "moe_intermediate_size": 768,
        "shared_expert_intermediate_size": 512,
        "tie_word_embeddings": True,
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(worker_train.hardware, "probe", lambda: _probe(48.0, 128.0))
    monkeypatch.setattr(worker_train, "_bf16_supported", lambda: True)
    monkeypatch.delenv("OUTFALL_BASE_MODEL", raising=False)
    monkeypatch.delenv("OUTFALL_DATASET_KIND", raising=False)

    plan = worker_train.plan_model(base_override=str(model_dir))
    assert plan.base_model == str(model_dir)
    assert 30.0 < plan.params_b < 45.0, plan.params_b
    assert plan.supported is True
    assert plan.load_in_4bit is True
    assert plan.dataset_kind == "native"


def test_dataset_kind_can_be_forced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(worker_train.hardware, "probe", lambda: _probe(16.0, 32.0))
    monkeypatch.setattr(worker_train, "_bf16_supported", lambda: False)
    monkeypatch.delenv("OUTFALL_DATASET_KIND", raising=False)
    forced_native = worker_train.plan_model(
        base_override="Qwen/Qwen2.5-1.5B-Instruct", native=True
    )
    assert forced_native.dataset_kind == "native"
    forced_completion = worker_train.plan_model(
        base_override="Qwen/Qwen4-35B-A3B", native=False
    )
    assert forced_completion.dataset_kind == "completion"
    monkeypatch.setenv("OUTFALL_DATASET_KIND", "native")
    assert worker_train.plan_model(base_override="Qwen/Qwen2.5-1.5B-Instruct").dataset_kind == "native"


# ---------------------------------------------------------------------------
# LoRA targets
# ---------------------------------------------------------------------------


class _FakeModel:
    def __init__(self, *names: str) -> None:
        self._names = names

    def named_modules(self) -> list[tuple[str, None]]:
        return [(f"model.layers.0.{name}", None) for name in self._names]


class _CustomModel:
    def __init__(self, entries: list[tuple[str, None]]) -> None:
        self._entries = entries

    def named_modules(self) -> list[tuple[str, None]]:
        return list(self._entries)


def test_lora_targets_cover_qwen4_attention_and_moe_names() -> None:
    qwen_style = worker_train.lora_targets(
        _FakeModel(
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj", "gate",
        )
    )
    assert set(qwen_style) >= {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj", "gate",
    }

    mla = worker_train.lora_targets(
        _FakeModel(
            "q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj",
            "o_proj", "gate_up_proj", "down_proj",
        )
    )
    assert set(mla) == {
        "q_a_proj", "kv_a_proj_with_mqa", "q_b_proj", "kv_b_proj",
        "o_proj", "gate_up_proj", "down_proj",
    }


def test_lora_targets_skip_experts_container_and_no_match_is_empty() -> None:
    model = _CustomModel(
        [
            ("model.layers.0.mlp.experts", None),
            ("model.layers.0.mlp.experts.0.gate_proj", None),
            ("model.layers.0.mlp.experts.0.down_proj", None),
        ]
    )
    targets = worker_train.lora_targets(model)
    assert "experts" not in targets
    assert set(targets) == {"gate_proj", "down_proj"}

    assert worker_train.lora_targets(_FakeModel("embed_tokens")) == []


# ---------------------------------------------------------------------------
# Dataset staging
# ---------------------------------------------------------------------------


def test_stage_dataset_includes_native_file_when_present(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    native_payload = json.dumps(_text_row()) + "\n"
    (source / worker_train.NATIVE_DATASET).write_text(native_payload, encoding="utf-8")

    out = tmp_path / "out"
    info = worker_train.stage_dataset(out, source_dir=source)
    assert (out / worker_train.IDENTITY_DATASET).is_file()
    assert (out / worker_train.NATIVE_DATASET).is_file()
    assert (out / worker_train.NATIVE_DATASET).read_text(encoding="utf-8") == native_payload
    assert info["qwen4"] == {"path": str(out / worker_train.NATIVE_DATASET), "rows": 1}


def test_stage_dataset_tolerates_missing_native_file(tmp_path: Path) -> None:
    source = tmp_path / "empty-source"
    source.mkdir()
    out = tmp_path / "out"
    info = worker_train.stage_dataset(out, source_dir=source)
    assert (out / worker_train.IDENTITY_DATASET).is_file()
    assert not (out / worker_train.NATIVE_DATASET).exists()
    assert info["qwen4"] is None
