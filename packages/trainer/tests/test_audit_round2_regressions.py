"""Regression tests for all round-2 audit findings in packages/trainer and CI workflow."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from local_rag_ft.benchmark import _is_onnx_dir, _model_generator, _select_onnx_file
from local_rag_ft.bridge import Bridge
from local_rag_ft.cli import main as cli_main
from local_rag_ft.config import Project
from local_rag_ft.evaluate import hf_generator
from local_rag_ft.gate import decide
from local_rag_ft.pipeline import run_gate
from local_rag_ft.score import (
    Rubric,
    check_citation_grounding,
    extract_passage_citations,
    has_invalid_passage_citation,
    has_invented_url,
    score_answer,
)


def test_high2_tilde_fences_and_double_backtick_spans() -> None:
    fenced = "Intro [1].\n~~~python\nx = arr[9]\n~~~\nOutro."
    assert extract_passage_citations(fenced) == [1]
    assert not has_invalid_passage_citation(fenced, [{"text": "Intro"}])

    dbl = "Use ``arr[9] and `nested` [8]`` and see [1]."
    assert extract_passage_citations(dbl) == [1]
    assert not has_invalid_passage_citation(dbl, [{"text": "Use arr and see."}])


def test_high3_multi_citation_numeric_grounding() -> None:
    chunks = [
        {"title": "Release", "heading": None, "text": "Version 2.0 shipped in 2024 with improvements."},
        {"title": "Perf", "heading": None, "text": "The new runtime reduced latency to 50 ms."},
    ]
    answer = "Version 2.0 shipped in 2024 [1] and reduced latency to 50 ms [2]."
    report = check_citation_grounding(answer, chunks)
    assert report["groundedSentences"] == 1
    assert report["ungroundedSentences"] == 0
    assert report["groundingRate"] == 1.0

    rubric = Rubric(validate_passage_citations=True)
    scored = score_answer(answer=answer, expect="answer", key_facts=["2.0", "50 ms"], chunks=chunks, rubric=rubric)
    assert scored.label == "faithful"

    # Truly invented number still fails grounding and is labeled invented
    bad = "Version 2.0 shipped in 2025 [1] and reduced latency to 50 ms [2]."
    bad_report = check_citation_grounding(bad, chunks)
    assert bad_report["ungroundedSentences"] == 1
    assert any(c["reason"] == "number-mismatch" for c in bad_report["ungroundedCitations"])
    bad_scored = score_answer(answer=bad, expect="answer", key_facts=["2.0", "50 ms"], chunks=chunks, rubric=rubric)
    assert bad_scored.label == "invented"


def test_medium2_hf_generator_uses_preferred_dtype(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class DummyModel:
        device = "cpu"

        def eval(self) -> None:
            pass

    class DummyAutoModel:
        @staticmethod
        def from_pretrained(path: Path, **kwargs: object) -> DummyModel:
            captured.update(kwargs)
            return DummyModel()

    class DummyAutoTokenizer:
        @staticmethod
        def from_pretrained(path: Path) -> object:
            return object()

    sentinel_dtype = object()
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(AutoModelForCausalLM=DummyAutoModel, AutoTokenizer=DummyAutoTokenizer),
    )
    monkeypatch.setattr("local_rag_ft.train_lora._preferred_dtype", lambda: sentinel_dtype)

    hf_generator(tmp_path, {"maxNewTokens": 16, "repetitionPenalty": 1.1})
    assert captured["torch_dtype"] is sentinel_dtype


def test_medium4_unicode_cyrillic_grounding_not_1_0() -> None:
    chunks = [{"title": "Docs", "heading": None, "text": "Kubernetes orchestrates container workloads."}]
    answer = "Совершенно вымышленное предложение про космос [1]."
    report = check_citation_grounding(answer, chunks)
    assert report["ungroundedSentences"] == 1
    assert report["groundingRate"] == 0.0
    assert report["ungroundedCitations"][0]["reason"] == "low-overlap"


def test_medium5_gate_min_citation_grounding_wired_and_zero_citations(tmp_path: Path) -> None:
    # 0 citations on answered items fails when min_citation_grounding_rate > 0
    items_no_cites = [
        {"id": "q1", "expect": "answer", "label": "faithful", "citationGrounding": {"citedSentences": 0, "groundedSentences": 0}},
    ]
    d_fail = decide(
        fixed_items=items_no_cites,
        auto_items=[],
        previous_invented=None,
        min_useful=1,
        min_citation_grounding_rate=0.8,
    )
    assert not d_fail.passed
    assert any("0 cited sentences" in r for r in d_fail.reasons)

    # Passes when min_citation_grounding_rate == 0
    d_zero = decide(
        fixed_items=items_no_cites,
        auto_items=[],
        previous_invented=None,
        min_useful=1,
        min_citation_grounding_rate=0.0,
    )
    assert d_zero.passed

    # Wired through Project.gate and pipeline.run_gate
    cfg_path = tmp_path / "rag-chat.config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "locales": {"default": "en", "supported": ["en"]},
                "trainer": {"gate": {"minUseful": 1, "minCitationGroundingRate": 0.9}},
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "small-model.json"
    manifest_path.write_text(json.dumps({"id": "owner/model", "revision": "rev1", "baseModel": "base/model"}), encoding="utf-8")
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text("[]", encoding="utf-8")
    eval_path = tmp_path / "eval.json"
    eval_path.write_text("[]", encoding="utf-8")

    project = Project.load(
        config_path=cfg_path,
        manifest_path=manifest_path,
        corpus_path=corpus_path,
        eval_questions_path=eval_path,
        workdir=tmp_path / "work",
    )
    report = {
        "repoId": "owner/model",
        "previousRevision": "rev1",
        "fixed": {
            "items": [
                {
                    "id": "q1",
                    "expect": "answer",
                    "label": "faithful",
                    "citationGrounding": {"citedSentences": 2, "groundedSentences": 1},
                }
            ]
        },
        "auto": {"items": []},
    }
    decision, _ = run_gate(project, report, previous_report=lambda _r, _rev: None)
    assert not decision.passed
    assert any("citation grounding rate" in r for r in decision.reasons)

    # CLI override lowers threshold -> passes
    decision2, _ = run_gate(
        project, report, previous_report=lambda _r, _rev: None, min_citation_grounding_rate=0.5
    )
    assert decision2.passed


def test_medium6_bridge_keeps_embeddings_path_when_hybrid_disabled(tmp_path: Path) -> None:
    cfg_path = tmp_path / "rag-chat.config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "locales": {"default": "en", "supported": ["en"]},
                "retriever": {"hybrid": {"enabled": False, "embeddingsPath": "emb.json"}},
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "small-model.json"
    manifest_path.write_text(json.dumps({"id": "owner/model", "revision": "rev1", "baseModel": "base/model"}), encoding="utf-8")
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text("[]", encoding="utf-8")
    eval_path = tmp_path / "eval.json"
    eval_path.write_text("[]", encoding="utf-8")

    project = Project.load(
        config_path=cfg_path,
        manifest_path=manifest_path,
        corpus_path=corpus_path,
        eval_questions_path=eval_path,
        workdir=tmp_path / "work",
    )
    bridge = Bridge.from_project(project)
    assert bridge.embeddings_path == (tmp_path / "emb.json").resolve()


def test_medium7_score_link_check_parity_with_links_ts() -> None:
    chunks = [{"href": "/docs/app", "text": "See /docs/application for details.", "citation": "", "title": "", "heading": ""}]
    # Dangerous schemes blocked even if text mentions them
    assert has_invented_url("Click [here](javascript:alert(1)).", chunks)
    assert has_invented_url("Click [here](data:text/html,hi).", chunks)
    assert has_invented_url("Click [here](vbscript:msgbox(1)).", chunks)
    assert has_invented_url("Click [here](//evil.example/x).", chunks)
    # Bare bracketed paths checked
    assert has_invented_url("See [/invented/path] for more.", chunks)
    assert not has_invented_url("See [/docs/app] for more.", chunks)
    # Bounded matching: /docs/app2 is not grounded by /docs/application
    assert has_invented_url("See [link](/docs/applicat).", chunks)
    assert not has_invented_url("See [link](/docs/application).", chunks)


def test_low3_retrain_workflow_hardening() -> None:
    wf = (Path(__file__).resolve().parents[3] / ".github" / "workflows" / "retrain-reusable.yml").read_text(
        encoding="utf-8"
    )
    assert 'realpath -m -- "$GITHUB_WORKSPACE"' in wf
    assert 'realpath -m -- "$WORKDIR"' in wf
    assert '"$ws_real"/.git' in wf
    assert '"$ws_real"/.local-rag-chat' in wf
    assert '"$ws_real"/.*' in wf
    assert "$LRF_FILES" not in wf


def test_low4_sweep_thresholds_validates_k_and_top_upfront(capsys: pytest.CaptureFixture[str]) -> None:
    base = [
        "sweep-thresholds",
        "--config", "nonexistent.json",
        "--manifest", "nonexistent.json",
        "--corpus", "nonexistent.json",
        "--eval-questions", "nonexistent.json",
    ]
    assert cli_main([*base, "--k", "0"]) == 2
    assert "--k must be a positive integer" in capsys.readouterr().err

    assert cli_main([*base, "--top", "-1"]) == 2
    assert "--top must be a positive integer" in capsys.readouterr().err


def test_low6_benchmark_deterministic_onnx_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "model_intermediate.onnx").write_bytes(b"int")
    (onnx_dir / "model_q4.onnx").write_bytes(b"q4")
    (onnx_dir / "model_q4f16.onnx").write_bytes(b"q4f16")

    assert _is_onnx_dir(tmp_path)
    assert _select_onnx_file(tmp_path) == ("onnx", "model_q4f16.onnx")

    # Intermediate-only dir is not a valid final ONNX dir
    int_only = tmp_path / "int_only"
    int_only.mkdir()
    (int_only / "model_intermediate.onnx").write_bytes(b"int")
    assert not _is_onnx_dir(int_only)

    captured: dict[str, object] = {}

    class DummyORT:
        @staticmethod
        def from_pretrained(model_ref: str, **kwargs: object) -> object:
            captured["model_ref"] = model_ref
            captured.update(kwargs)
            return object()

    class DummyTok:
        @staticmethod
        def from_pretrained(model_ref: str) -> object:
            return object()

    monkeypatch.setitem(sys.modules, "optimum", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "optimum.onnxruntime", types.SimpleNamespace(ORTModelForCausalLM=DummyORT))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=DummyTok))

    _model_generator(str(tmp_path), {"maxNewTokens": 16})
    assert captured["subfolder"] == "onnx"
    assert captured["file_name"] == "model_q4f16.onnx"
