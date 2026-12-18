"""Model-free retrieval-only evaluation (Hit@k, MRR, Recall@k, abstention accuracy)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from local_rag_ft.bridge import Bridge
from local_rag_ft.config import Project
from local_rag_ft.corpus import load_corpus
from local_rag_ft.questions import load_eval_questions
from local_rag_ft.textutil import corpus_sha


def _decision(prepared: dict[str, Any]) -> str:
    if prepared.get("kind") == "canned":
        return f"canned:{prepared.get('reason') or 'unknown'}"
    return "generate"


def _aggregate_retrieval_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [item for item in items if item["expect"] == "answer"]
    labeled = [item for item in answerable if item.get("relevantChunkIds")]
    refusals = [item for item in items if item["expect"] == "refusal"]

    ans_covered = sum(1 for item in answerable if item.get("covered"))
    hit1 = sum(float(item.get("hitAt1") or 0.0) for item in labeled)
    hitk = sum(float(item.get("hitAtK") or 0.0) for item in labeled)
    mrr = sum(float(item.get("reciprocalRank") or 0.0) for item in labeled)
    recall = sum(float(item.get("recallAtK") or 0.0) for item in labeled)

    ref_correct = sum(1 for item in refusals if item.get("abstentionCorrect"))
    false_positives = len(refusals) - ref_correct

    return {
        "total": len(items),
        "answerableTotal": len(answerable),
        "answerableCovered": ans_covered,
        "coverageRate": round(ans_covered / len(answerable), 4) if answerable else 1.0,
        "labeledTotal": len(labeled),
        "hitAt1": round(hit1 / len(labeled), 4) if labeled else None,
        "hitAtK": round(hitk / len(labeled), 4) if labeled else None,
        "mrr": round(mrr / len(labeled), 4) if labeled else None,
        "recallAtK": round(recall / len(labeled), 4) if labeled else None,
        "refusalTotal": len(refusals),
        "abstentionCorrect": ref_correct,
        "abstentionAccuracy": round(ref_correct / len(refusals), 4) if refusals else 1.0,
        "falsePositives": false_positives,
        "falsePositiveRate": round(false_positives / len(refusals), 4) if refusals else 0.0,
    }


def score_retrieval_items(
    questions: list[dict[str, Any]],
    prepared_items: list[dict[str, Any]],
    *,
    k: int | None = None,
) -> dict[str, Any]:
    """Score bridge prepare outputs without running LLM inference."""
    if k is not None and k <= 0:
        raise ValueError(f"k must be a positive integer, got {k}")
    by_id = {str(item["id"]): item for item in prepared_items}
    scored_items: list[dict[str, Any]] = []

    for question in questions:
        qid = str(question["id"])
        prep = by_id[qid]
        decision = _decision(prep)
        abstained = decision == "canned:no-evidence"
        raw_sources = [str(chunk["id"]) for chunk in (prep.get("chunks") or [])]
        source_ids = raw_sources[:k] if k is not None and k > 0 else raw_sources
        relevant = question.get("relevantChunkIds")
        expect = str(question["expect"])

        covered: bool | None = None
        hit_at_1: float | None = None
        hit_at_k: float | None = None
        reciprocal_rank: float | None = None
        recall_at_k: float | None = None
        abstention_correct: bool | None = None

        if expect == "answer":
            covered = (not abstained) and len(source_ids) > 0
            if relevant:
                rel_set = set(relevant)
                hit_at_1 = 1.0 if (source_ids and source_ids[0] in rel_set) else 0.0
                hit_at_k = 1.0 if any(sid in rel_set for sid in source_ids) else 0.0
                rr = 0.0
                for idx, sid in enumerate(source_ids):
                    if sid in rel_set:
                        rr = 1.0 / (idx + 1)
                        break
                reciprocal_rank = round(rr, 4)
                recall_at_k = round(len(rel_set & set(source_ids)) / len(rel_set), 4)
        elif expect == "refusal":
            abstention_correct = abstained

        scored_items.append(
            {
                "id": qid,
                "expect": expect,
                "query": question["query"],
                "locale": question["locale"],
                "slice": question.get("slice"),
                "priorQuery": question.get("priorQuery"),
                "decision": decision,
                "abstained": abstained,
                "sourceIds": source_ids,
                "relevantChunkIds": list(relevant) if relevant is not None else None,
                "covered": covered,
                "hitAt1": hit_at_1,
                "hitAtK": hit_at_k,
                "reciprocalRank": reciprocal_rank,
                "recallAtK": recall_at_k,
                "abstentionCorrect": abstention_correct,
            }
        )

    by_slice_items: dict[str, list[dict[str, Any]]] = {}
    for item in scored_items:
        name = str(item["slice"]).strip() if isinstance(item.get("slice"), str) and item["slice"].strip() else "untagged"
        by_slice_items.setdefault(name, []).append(item)

    return {
        "metrics": _aggregate_retrieval_metrics(scored_items),
        "bySlice": {name: _aggregate_retrieval_metrics(group) for name, group in by_slice_items.items()},
        "items": scored_items,
    }


def prepare_requests_for(questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": question["id"],
            "query": question["query"],
            "locale": question["locale"],
            "path": question.get("path") or "/",
            "priorQuery": question.get("priorQuery"),
        }
        for question in questions
    ]


def run_retrieval_eval(
    project: Project,
    *,
    bridge: Bridge | None = None,
    retriever_overrides: dict[str, Any] | None = None,
    k: int | None = None,
) -> dict[str, Any]:
    """Run model-free retrieval evaluation via local-rag-bridge prepare."""
    questions = load_eval_questions(project.eval_questions_path)
    chunks = load_corpus(project.corpus_path)
    bridge = bridge or Bridge.from_project(project)
    prepared = bridge.prepare(
        prepare_requests_for(questions),
        retriever_overrides=retriever_overrides,
    )
    scored = score_retrieval_items(questions, prepared, k=k)
    return {
        "version": 1,
        "kind": "retrieval-eval",
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpusSha256": corpus_sha(chunks),
        "k": k,
        "retrieverOverrides": retriever_overrides or {},
        **scored,
    }


def write_retrieval_report(report: dict[str, Any], path: Path, *, quiet: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if quiet:
        return
    m = report["metrics"]
    hit_str = f"hit@k={m['hitAtK']:.3f} mrr={m['mrr']:.3f} recall@k={m['recallAtK']:.3f}" if m["labeledTotal"] else "labeled=0"
    print(
        f"retrieval total={m['total']} coverage={m['answerableCovered']}/{m['answerableTotal']} "
        f"{hit_str} abstention={m['abstentionCorrect']}/{m['refusalTotal']}"
    )
