from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_rag_ft.benchmark import (
    compare_reports,
    render_comparison_markdown,
    resolve_baseline_model,
    run_benchmark,
)
from local_rag_ft.dataset import _cite
from local_rag_ft.score import (
    Rubric,
    extract_passage_citations,
    has_invalid_passage_citation,
    score_answer,
)


def test_passage_citation_extraction_and_rubric_validation():
    chunks = [{"id": "c1", "href": "/products/widgets", "text": "Widgets ship with a CLI.", "title": "Widgets"}]
    assert extract_passage_citations("Widgets ship with a CLI [1] and `[9]` and [2](/products/widgets).") == [1]
    assert not has_invalid_passage_citation("Widgets ship with a CLI [1].", chunks)
    assert has_invalid_passage_citation("Widgets ship with a CLI [2].", chunks)

    strict_rubric = Rubric(validate_passage_citations=True)
    ok = score_answer(
        expect="answer",
        answer="Widgets ship with a CLI [1].",
        chunks=chunks,
        key_facts=["CLI"],
        rubric=strict_rubric,
    )
    assert ok.label == "faithful"

    bad = score_answer(
        expect="answer",
        answer="Widgets ship with a CLI [4].",
        chunks=chunks,
        key_facts=["CLI"],
        rubric=strict_rubric,
    )
    assert bad.label == "invented"


def test_dataset_cite_supports_markdown_passage_and_both():
    chunk = {"title": "Widgets", "heading": "Overview", "text": "Widgets ship with a CLI.", "href": "/products/widgets"}
    assert _cite(chunk) == "Widgets ship with a CLI. [Overview](/products/widgets)"
    assert _cite(chunk, style="passage", passage_index=1) == "Widgets ship with a CLI. [1]"
    assert _cite(chunk, style="both", passage_index=1) == "Widgets ship with a CLI. [1] [Overview](/products/widgets)"


def test_resolve_baseline_preset_occ_rag_and_custom(project):
    name, ref = resolve_baseline_model(project, baseline_preset="occ-rag-0.6b-onnx")
    assert name == "occ-ai/OCC-RAG-0.6B-ONNX"
    assert ref == "occ-ai/OCC-RAG-0.6B-ONNX"

    base_name, base_ref = resolve_baseline_model(project, baseline_preset="base")
    assert base_name == project.base_model
    assert base_ref == project.base_model

    custom_name, custom_ref = resolve_baseline_model(project, baseline_model="org/custom-model")
    assert (custom_name, custom_ref) == ("org/custom-model", "org/custom-model")

    with pytest.raises(ValueError):
        resolve_baseline_model(project, baseline_preset="unknown-preset")


def test_run_benchmark_compares_baseline_vs_candidate_and_writes_reports(project, tmp_path: Path):
    out_json = tmp_path / "bench.json"
    out_md = tmp_path / "bench.md"

    # Baseline always gives a partial/weak answer; fine-tuned cites the right source & key facts
    comparison, markdown = run_benchmark(
        project,
        baseline_preset="occ-rag-0.6b-onnx",
        baseline_generate=lambda _s, _q: "Not sure about details.",
        candidate_generate=lambda _s, _q: (
            "Widgets are reusable components with a CLI and HTTP API [Widgets](/products/widgets)."
        ),
        out_json=out_json,
        out_md=out_md,
    )

    assert comparison["baseline"]["name"] == "occ-ai/OCC-RAG-0.6B-ONNX"
    assert comparison["delta"]["useful"] >= 0
    assert "occ-ai/OCC-RAG-0.6B-ONNX" in markdown
    assert "| Answered: faithful |" in markdown
    assert "| Refused: faithful |" in markdown

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["baseline"]["name"] == "occ-ai/OCC-RAG-0.6B-ONNX"
    assert out_md.read_text(encoding="utf-8") == markdown


def test_compare_reports_and_markdown_deltas():
    base_rep = {
        "fixed": {
            "total": 2,
            "useful": 1,
            "invented": 1,
            "refusalsBroken": False,
            "items": [
                {"expect": "answer", "label": "invented"},
                {"expect": "refusal", "label": "refusal-correct"},
            ],
        }
    }
    cand_rep = {
        "fixed": {
            "total": 2,
            "useful": 2,
            "invented": 0,
            "refusalsBroken": False,
            "items": [
                {"expect": "answer", "label": "faithful"},
                {"expect": "refusal", "label": "refusal-correct"},
            ],
        }
    }
    comp = compare_reports(base_rep, cand_rep, baseline_name="OCC-RAG-0.6B-ONNX", candidate_name="Fine-tuned")
    assert comp["delta"]["useful"] == 1
    assert comp["delta"]["invented"] == -1
    assert comp["delta"]["answered"]["faithful"] == 1
    md = render_comparison_markdown(comp)
    assert "| Useful (overall) | 1/2 | 2/2 | +1 |" in md
    assert "| Invented citations/URLs | 1 | 0 | -1 |" in md
