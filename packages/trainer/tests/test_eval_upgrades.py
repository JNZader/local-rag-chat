"""Tests for retrieval-only eval, eval-diff, slices/multi-turn, citation grounding, and threshold sweep."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_rag_ft import cli
from local_rag_ft.bridge import Bridge
from local_rag_ft.config import ConfigError
from local_rag_ft.diff import diff_reports, render_diff_text
from local_rag_ft.evaluate import run_eval
from local_rag_ft.questions import load_eval_questions
from local_rag_ft.retrieval_eval import run_retrieval_eval, score_retrieval_items
from local_rag_ft.score import check_citation_grounding
from local_rag_ft.sweep import build_grid_combinations, render_sweep_table, run_threshold_sweep


def test_questions_schema_supports_relevant_chunks_slice_and_prior_query(tmp_path: Path):
    qfile = tmp_path / "questions.json"
    qfile.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "q1",
                        "locale": "en",
                        "expect": "answer",
                        "query": "and how does it work?",
                        "priorQuery": "Tell me about widgets",
                        "slice": "follow-up",
                        "relevantChunkIds": ["en:doc:widgets:0"],
                        "keyFacts": ["widgets"],
                    },
                    {
                        "id": "q2",
                        "locale": "en",
                        "expect": "answer",
                        "query": "widgets cli",
                        "prior_query": "widgets overview",
                        "relevant_chunk_ids": ["en:doc:widgets:0"],
                        "keyFacts": ["CLI"],
                    },
                    {
                        "id": "q3",
                        "locale": "en",
                        "expect": "refusal",
                        "query": "weather on mars",
                        "slice": "near-miss",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = load_eval_questions(qfile)
    assert loaded[0]["priorQuery"] == "Tell me about widgets"
    assert loaded[0]["slice"] == "follow-up"
    assert loaded[0]["relevantChunkIds"] == ["en:doc:widgets:0"]
    assert loaded[1]["priorQuery"] == "widgets overview"
    assert loaded[1]["relevantChunkIds"] == ["en:doc:widgets:0"]
    assert "slice" not in loaded[1]
    assert loaded[2]["slice"] == "near-miss"
    assert loaded[2]["priorQuery"] is None

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            [
                {
                    "id": "b1",
                    "locale": "en",
                    "expect": "refusal",
                    "query": "test",
                    "relevantChunkIds": [123],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="relevantChunkIds"):
        load_eval_questions(bad)


def test_sentence_level_citation_grounding():
    chunks = [
        {"id": "c1", "title": "Widgets", "heading": "CLI", "text": "Widgets ship with a CLI on port 8080."},
        {"id": "c2", "title": "Billing", "heading": None, "text": "Enterprise plans cost 49 dollars monthly."},
    ]
    good = check_citation_grounding(
        "Widgets ship with a CLI on port 8080 [1]. Enterprise plans cost 49 dollars monthly [2].",
        chunks,
    )
    assert good["citedSentences"] == 2
    assert good["groundedSentences"] == 2
    assert good["ungroundedSentences"] == 0
    assert good["groundingRate"] == 1.0

    cross = check_citation_grounding(
        "Enterprise plans cost 49 dollars monthly [1].",
        chunks,
    )
    assert cross["ungroundedSentences"] == 1
    assert cross["ungroundedCitations"][0]["reason"] == "number-mismatch"

    low_overlap = check_citation_grounding(
        "Quantum telescopes observe distant galaxies [1].",
        chunks,
    )
    assert low_overlap["ungroundedSentences"] == 1
    assert low_overlap["ungroundedCitations"][0]["reason"] == "low-overlap"

    out_of_range = check_citation_grounding("Widgets ship with a CLI [9].", chunks)
    assert out_of_range["ungroundedSentences"] == 1
    assert out_of_range["ungroundedCitations"][0]["reason"] == "out-of-range"


def test_retrieval_eval_metrics_and_bridge_integration(project):
    corpus_data = json.loads(project.corpus_path.read_text(encoding="utf-8"))
    chunks = corpus_data["chunks"] if isinstance(corpus_data, dict) else corpus_data
    first_en = next(c for c in chunks if c["locale"] == "en")

    project.eval_questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "exact",
                        "locale": "en",
                        "expect": "answer",
                        "query": first_en["title"],
                        "slice": "exact",
                        "relevantChunkIds": [first_en["id"]],
                        "keyFacts": [first_en["title"]],
                    },
                    {
                        "id": "followup",
                        "locale": "en",
                        "expect": "answer",
                        "query": "and how does it work?",
                        "priorQuery": f"Tell me about {first_en['title']}",
                        "slice": "follow-up",
                        "relevantChunkIds": [first_en["id"]],
                        "keyFacts": [first_en["title"]],
                    },
                    {
                        "id": "ood",
                        "locale": "en",
                        "expect": "refusal",
                        "query": "What is the weather on Mars tomorrow?",
                        "slice": "off-topic",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    report = run_retrieval_eval(project)
    assert report["kind"] == "retrieval-eval"
    m = report["metrics"]
    assert m["total"] == 3
    assert m["labeledTotal"] == 2
    assert m["hitAtK"] == 1.0
    assert m["mrr"] > 0.0
    assert m["recallAtK"] == 1.0
    assert m["abstentionAccuracy"] == 1.0
    assert m["falsePositiveRate"] == 0.0
    assert set(report["bySlice"].keys()) == {"exact", "follow-up", "off-topic"}
    assert report["bySlice"]["follow-up"]["hitAtK"] == 1.0


def test_run_eval_passes_prior_query_and_records_slices_and_grounding(project):
    corpus_data = json.loads(project.corpus_path.read_text(encoding="utf-8"))
    chunks = corpus_data["chunks"] if isinstance(corpus_data, dict) else corpus_data
    first_en = next(c for c in chunks if c["locale"] == "en")

    project.eval_questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "id": "f1",
                        "locale": "en",
                        "expect": "answer",
                        "query": "and how does it work?",
                        "priorQuery": f"Tell me about {first_en['title']}",
                        "slice": "follow-up",
                        "relevantChunkIds": [first_en["id"]],
                        "keyFacts": [first_en["title"]],
                    },
                    {
                        "id": "r1",
                        "locale": "en",
                        "expect": "refusal",
                        "query": "Mars weather forecast",
                        "slice": "off-topic",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    def fake_gen(_system: str, _question: str) -> str:
        return f"{first_en['title']} {first_en['text'][:40]} [1]."

    report = run_eval(project, generate=fake_gen, previous=None)
    fixed = report["fixed"]
    assert "bySlice" in fixed
    assert "follow-up" in fixed["bySlice"]
    assert "off-topic" in fixed["bySlice"]
    assert fixed["citationGrounding"]["citedSentences"] == 1
    assert fixed["citationGrounding"]["groundingRate"] == 1.0
    f1_item = next(item for item in fixed["items"] if item["id"] == "f1")
    assert f1_item["priorQuery"] == f"Tell me about {first_en['title']}"
    assert f1_item["questionSlice"] == "follow-up"
    assert f1_item["canned"] is False


def test_eval_diff_for_full_and_retrieval_reports(tmp_path: Path):
    base_full = {
        "fixed": {
            "useful": 1,
            "invented": 1,
            "refusalsBroken": False,
            "citationGrounding": {"groundingRate": 0.5},
            "items": [
                {
                    "id": "q1",
                    "expect": "answer",
                    "questionSlice": "typos",
                    "query": "widgtes",
                    "label": "partial",
                    "faithfulness": "unsupported",
                    "matchedFacts": 0,
                    "factCount": 1,
                    "sourceIds": ["c-old"],
                    "citationGrounding": {"groundingRate": 0.0, "ungroundedSentences": 1},
                },
                {
                    "id": "q2",
                    "expect": "answer",
                    "questionSlice": "exact",
                    "query": "widgets",
                    "label": "faithful",
                    "faithfulness": "faithful",
                    "matchedFacts": 1,
                    "factCount": 1,
                    "sourceIds": ["c1"],
                    "citationGrounding": {"groundingRate": 1.0, "ungroundedSentences": 0},
                },
            ],
        }
    }
    cand_full = {
        "fixed": {
            "useful": 1,
            "invented": 0,
            "refusalsBroken": False,
            "citationGrounding": {"groundingRate": 1.0},
            "items": [
                {
                    "id": "q1",
                    "expect": "answer",
                    "questionSlice": "typos",
                    "query": "widgtes",
                    "label": "faithful",
                    "faithfulness": "faithful",
                    "matchedFacts": 1,
                    "factCount": 1,
                    "sourceIds": ["c-new"],
                    "citationGrounding": {"groundingRate": 1.0, "ungroundedSentences": 0},
                },
                {
                    "id": "q2",
                    "expect": "answer",
                    "questionSlice": "exact",
                    "query": "widgets",
                    "label": "partial",
                    "faithfulness": "unsupported",
                    "matchedFacts": 0,
                    "factCount": 1,
                    "sourceIds": ["c1"],
                    "citationGrounding": {"groundingRate": 1.0, "ungroundedSentences": 0},
                },
                {
                    "id": "q3",
                    "expect": "refusal",
                    "questionSlice": "near-miss",
                    "query": "mars",
                    "label": "refusal-correct",
                    "faithfulness": "faithful",
                    "matchedFacts": 0,
                    "factCount": 0,
                    "sourceIds": [],
                    "citationGrounding": {"groundingRate": 1.0, "ungroundedSentences": 0},
                },
            ],
        }
    }

    diff = diff_reports(base_full, cand_full)
    assert diff["summary"]["wins"] == 1
    assert diff["summary"]["regressions"] == 1
    assert diff["wins"][0]["id"] == "q1"
    assert diff["wins"][0]["sourceDiff"] == {"added": ["c-new"], "removed": ["c-old"]}
    assert diff["regressions"][0]["id"] == "q2"
    assert diff["addedIds"] == ["q3"]
    rendered = render_diff_text(diff)
    assert "Wins:" in rendered and "Regressions:" in rendered and "q1 [typos]" in rendered

    # Retrieval-only diff
    base_ret = {
        "kind": "retrieval-eval",
        "metrics": {"hitAtK": 0.0, "abstentionAccuracy": 1.0},
        "items": [
            {
                "id": "r1",
                "expect": "answer",
                "slice": "typos",
                "query": "widgtes",
                "decision": "canned:no-evidence",
                "covered": False,
                "hitAtK": 0.0,
                "reciprocalRank": 0.0,
                "recallAtK": 0.0,
                "relevantChunkIds": ["c1"],
                "sourceIds": [],
            }
        ],
    }
    cand_ret = {
        "kind": "retrieval-eval",
        "metrics": {"hitAtK": 1.0, "abstentionAccuracy": 1.0},
        "items": [
            {
                "id": "r1",
                "expect": "answer",
                "slice": "typos",
                "query": "widgtes",
                "decision": "generate",
                "covered": True,
                "hitAtK": 1.0,
                "reciprocalRank": 1.0,
                "recallAtK": 1.0,
                "relevantChunkIds": ["c1"],
                "sourceIds": ["c1"],
            }
        ],
    }
    rdiff = diff_reports(base_ret, cand_ret)
    assert rdiff["kind"] == "retrieval-eval"
    assert rdiff["summary"]["wins"] == 1
    assert rdiff["summary"]["aggregateDelta"]["hitAtK"] == 1.0

    # CLI eval-diff
    bp = tmp_path / "base.json"
    cp = tmp_path / "cand.json"
    out = tmp_path / "diff.json"
    bp.write_text(json.dumps(base_ret), encoding="utf-8")
    cp.write_text(json.dumps(cand_ret), encoding="utf-8")
    rc = cli.main(["eval-diff", str(bp), str(cp), "--out", str(out)])
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["summary"]["wins"] == 1


def test_threshold_sweep_via_single_bridge_invocation(project, tmp_path: Path):
    assert len(build_grid_combinations({"coreTokenFloor": [0.25, 0.5], "typoWeight": [0.35, 0.5]})) == 4

    report = run_threshold_sweep(
        project,
        grid={"coreTokenFloor": [0.25, 0.5, 0.9], "typoWeight": [0.4, 0.5]},
    )
    assert report["kind"] == "threshold-sweep"
    assert report["totalConfigs"] == 6
    assert report["recommended"] is not None
    assert "retriever" in report["recommended"]["configSnippet"]
    assert len(report["paretoIds"]) >= 1
    table = render_sweep_table(report, top=4)
    assert "threshold-sweep: 6 configs" in table
    assert "Recommended config snippet:" in table

    out_path = tmp_path / "sweep.json"
    rc = cli.main(
        [
            "sweep-thresholds",
            "--config",
            str(project.config_path),
            "--manifest",
            str(project.manifest_path),
            "--corpus",
            str(project.corpus_path),
            "--eval-questions",
            str(project.eval_questions_path),
            "--workdir",
            str(project.workdir),
            "--core-token-floor",
            "0.25,0.5",
            "--typo-weight",
            "0.4,0.5",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["totalConfigs"] == 4
