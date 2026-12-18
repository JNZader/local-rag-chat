"""The portfolio adapter example must stay valid against the real trainer and bridge."""

from collections import Counter
from pathlib import Path

import pytest

from local_rag_ft.bridge import Bridge
from local_rag_ft.config import Project
from local_rag_ft.corpus import load_corpus
from local_rag_ft.questions import load_eval_questions

EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "portfolio-adapter"


@pytest.fixture
def example() -> Project:
    return Project.load(
        config_path=EXAMPLE / "rag-chat.config.json",
        manifest_path=EXAMPLE / "small-model.json",
        corpus_path=EXAMPLE / "corpus.sample.json",
        eval_questions_path=EXAMPLE / "eval-questions.json",
        workdir=EXAMPLE / "artifacts-unused",
    )


def test_example_files_load_with_the_generic_schema(example):
    assert example.export_backend == "lfm-onnx-export"
    assert example.base_model == "LiquidAI/LFM2.5-350M"
    assert example.refusal_text("es") == "No tengo una cita publicada sobre eso."
    assert example.sentinels["noEvidence"] == "NO_PUBLISHED_QUOTE"
    questions = load_eval_questions(example.eval_questions_path)
    assert Counter(q["expect"] for q in questions) == {"answer": 6, "refusal": 5, "greeting": 1}
    chunks = load_corpus(example.corpus_path)
    assert {c["locale"] for c in chunks} == {"es", "en"}
    assert example.gate["minUseful"] == 8


@pytest.mark.bridge
def test_example_questions_behave_through_the_real_bridge(example, built_bridge):
    bridge = Bridge(["node", str(built_bridge)], example.config_path, example.corpus_path)
    questions = {q["id"]: q for q in load_eval_questions(example.eval_questions_path)}
    prepared = {
        item["id"]: item
        for item in bridge.prepare(
            [{"id": q["id"], "query": q["query"], "locale": q["locale"], "path": q["path"]} for q in questions.values()]
        )
    }
    assert prepared["education-es"]["chunks"][0]["kind"] == "education"
    assert prepared["apigen-es"]["chunks"][0]["slug"] == "apigen"
    assert "OpenAPI" in prepared["apigen-es"]["chunks"][0]["text"]
    assert prepared["greeting-en"]["text"] == "PUBLISHED_QA_GREETING"
    for refused in ("price-es", "email-es", "offtopic-en", "injection-es"):
        assert prepared[refused]["text"] == "NO_PUBLISHED_QUOTE"
    for item in prepared.values():
        if item["kind"] == "generate":
            assert "Answer ONLY from SOURCES." in item["system"]
            assert "No tengo una cita publicada sobre eso." in item["system"] or "I have no published quote" in item["system"]
