"""Chat-template and assistant-loss compatibility for the portfolio comparison models."""

from __future__ import annotations

import types

import pytest

from local_rag_ft.chat import (
    apply_chat_template,
    assistant_loss_error,
    assistant_only_loss_supported,
    fold_system_into_user,
)
from local_rag_ft.train_lora import _sft_config, fit_rows


MESSAGES = [
    {"role": "system", "content": "Answer only from SOURCES."},
    {"role": "user", "content": "QUESTION:\nWhat is APiGen?"},
    {"role": "assistant", "content": "A code generation platform."},
]


def test_fold_system_into_user_merges_the_leading_system_turn():
    folded = fold_system_into_user(MESSAGES)
    assert [item["role"] for item in folded] == ["user", "assistant"]
    assert folded[0]["content"].startswith("Answer only from SOURCES.")
    assert "What is APiGen?" in folded[0]["content"]


def test_apply_chat_template_passes_enable_thinking_false():
    captured: list[dict] = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            captured.append({"messages": messages, **kwargs})
            return [1, 2, 3]

    apply_chat_template(Tokenizer(), MESSAGES[:2], tokenize=True, add_generation_prompt=True)
    assert captured[0]["enable_thinking"] is False
    assert captured[0]["add_generation_prompt"] is True


def test_apply_chat_template_retries_without_enable_thinking():
    captured: list[dict] = []

    class Tokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            captured.append({"tokenize": tokenize, "add_generation_prompt": add_generation_prompt})
            return [1, 2]

    assert apply_chat_template(Tokenizer(), MESSAGES[:2], tokenize=True, add_generation_prompt=True) == [1, 2]
    assert captured[0]["add_generation_prompt"] is True


def test_apply_chat_template_folds_system_when_the_template_rejects_it():
    seen: list[list[str]] = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            roles = [item["role"] for item in messages]
            seen.append(roles)
            if "system" in roles:
                raise ValueError("Conversation roles must alternate user/assistant; system role is not supported")
            return "folded"

    assert apply_chat_template(Tokenizer(), MESSAGES[:2], tokenize=False) == "folded"
    assert seen[0] == ["system", "user"]
    assert seen[-1] == ["user"]


def test_apply_chat_template_honors_explicit_fold_system():
    captured: list[list[str]] = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            captured.append([item["role"] for item in messages])
            return "ok"

    apply_chat_template(Tokenizer(), MESSAGES[:2], fold_system=True, tokenize=False)
    assert captured == [["user"]]


def test_assistant_only_loss_supported_when_template_has_generation_markers():
    tokenizer = types.SimpleNamespace(chat_template="...{% generation %}{{ content }}{% endgeneration %}")
    assert assistant_only_loss_supported(tokenizer) is True


def test_assistant_only_loss_unsupported_without_markers_or_trl():
    tokenizer = types.SimpleNamespace(chat_template="{{ messages }}")
    assert assistant_only_loss_supported(tokenizer) is False


def test_assistant_loss_error_matches_trl_messages():
    assert assistant_loss_error(ValueError("The chat template is not training-compatible"))
    assert assistant_loss_error(ValueError("missing {% generation %} markers"))
    assert assistant_loss_error(ValueError("missing generation markers"))
    assert not assistant_loss_error(RuntimeError("CUDA out of memory"))
    assert not assistant_loss_error(RuntimeError("text-generation failed during export"))
    assert not assistant_loss_error(RuntimeError("add_generation_prompt is invalid"))


def test_sft_config_can_disable_assistant_only_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: list[dict] = []

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            recorded.append(kwargs)

    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=types.SimpleNamespace(is_available=lambda: False, is_bf16_supported=lambda: False),
    )
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)
    monkeypatch.setitem(__import__("sys").modules, "trl", types.SimpleNamespace(SFTConfig=FakeSFTConfig))
    lora = {"epochs": 1, "batchSize": 1, "gradientAccumulation": 1, "learningRate": 1e-4, "maxSeqLength": 512}
    _sft_config("/tmp/out", lora, seed=1, assistant_only_loss=False)
    assert recorded[0].get("assistant_only_loss") is False


def test_fit_rows_uses_the_compat_chat_helper():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False):
            assert enable_thinking is False
            return [1, 2, 3]

    rows = [{"messages": MESSAGES}]
    kept = fit_rows(rows, Tokenizer(), max_len=8, enable_thinking=False, fold_system=True)
    assert kept[0]["messages"][0]["role"] == "user"


def test_fit_rows_stores_fallback_folded_messages():
    class Tokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False, enable_thinking=False):
            if any(item["role"] == "system" for item in messages):
                raise ValueError("system role is not supported")
            return [1, 2, 3]

    kept = fit_rows([{"messages": MESSAGES}], Tokenizer(), max_len=8, fold_system=False)
    assert [item["role"] for item in kept[0]["messages"]] == ["user", "assistant"]
    assert kept[0]["messages"][0]["content"].startswith("Answer only from SOURCES.")
