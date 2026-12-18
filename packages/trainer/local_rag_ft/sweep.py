"""Model-free retrieval threshold grid sweep via local-rag-bridge."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from local_rag_ft.bridge import Bridge
from local_rag_ft.config import Project
from local_rag_ft.corpus import load_corpus
from local_rag_ft.questions import load_eval_questions
from local_rag_ft.retrieval_eval import prepare_requests_for, score_retrieval_items
from local_rag_ft.textutil import corpus_sha

DEFAULT_BM25_GRID: dict[str, list[float]] = {
    "coreTokenFloor": [0.25, 0.4, 0.5],
    "typoWeight": [0.35, 0.5],
    "prefixWeight": [0.45, 0.6],
}

DEFAULT_HYBRID_GRID: dict[str, list[float]] = {
    "minCosineScore": [0.25, 0.35, 0.45],
    "minHybridScore": [0.0, 0.01],
}


def build_grid_combinations(grid: dict[str, list[float]]) -> list[dict[str, float]]:
    keys = [key for key, values in grid.items() if values]
    if not keys:
        return [{}]
    combos: list[dict[str, float]] = []
    for values in itertools.product(*(grid[key] for key in keys)):
        combos.append({key: float(val) for key, val in zip(keys, values)})
    return combos


def _answerable_quality(metrics: dict[str, Any]) -> float:
    if metrics.get("labeledTotal") and metrics.get("hitAtK") is not None and metrics.get("mrr") is not None:
        return round(0.5 * float(metrics["hitAtK"]) + 0.5 * float(metrics["mrr"]), 4)
    return float(metrics.get("coverageRate") or 0.0)


def _pareto_frontier(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return non-dominated configs on (answerableQuality, abstentionAccuracy)."""
    frontier: list[dict[str, Any]] = []
    for cand in results:
        cq = cand["answerableQuality"]
        ca = cand["metrics"]["abstentionAccuracy"]
        dominated = False
        for other in results:
            oq = other["answerableQuality"]
            oa = other["metrics"]["abstentionAccuracy"]
            if (oq >= cq and oa >= ca) and (oq > cq or oa > ca):
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    frontier.sort(key=lambda r: (-r["metrics"]["abstentionAccuracy"], -r["answerableQuality"]))
    return frontier


_FALLBACK_KEYS = frozenset({
    "typoTolerance", "prefixMatching", "typoWeight", "prefixWeight", "minPrefixLength", "maxPrefixExpansions",
})
_HYBRID_KEYS = frozenset({
    "enabled", "fusion", "bm25Weight", "semanticWeight", "rrfK",
    "minCosineScore", "minHybridScore", "minSemanticOnlyCosine", "semanticLexicalFloor",
})
_BOOSTER_KEYS = frozenset({
    "titleBonus", "preferSlug", "phraseBoost", "titleCooccurrenceBoost",
})


def _config_snippet(overrides: dict[str, Any]) -> dict[str, Any]:
    snippet: dict[str, Any] = {}
    fallback: dict[str, Any] = {}
    hybrid: dict[str, Any] = {}
    boosters: dict[str, Any] = {}
    for key, val in overrides.items():
        if key in _FALLBACK_KEYS:
            fallback[key] = val
        elif key in _HYBRID_KEYS:
            hybrid[key] = val
        elif key in _BOOSTER_KEYS:
            boosters[key] = val
        else:
            snippet[key] = val
    if fallback:
        snippet["fallback"] = fallback
    if hybrid:
        snippet["hybrid"] = hybrid
    if boosters:
        snippet["boosters"] = boosters
    return {"retriever": snippet}


def run_threshold_sweep(
    project: Project,
    *,
    bridge: Bridge | None = None,
    grid: dict[str, list[float]] | None = None,
    k: int | None = None,
) -> dict[str, Any]:
    """Sweep retrieval thresholds without invoking any LLM, reusing one bridge process."""
    questions = load_eval_questions(project.eval_questions_path)
    chunks = load_corpus(project.corpus_path)
    bridge = bridge or Bridge.from_project(project)

    effective_grid: dict[str, list[float]]
    if grid is not None:
        effective_grid = {key: list(values) for key, values in grid.items() if values}
    else:
        effective_grid = {key: list(values) for key, values in DEFAULT_BM25_GRID.items()}
        hybrid_cfg = (project.config.get("retriever") or {}).get("hybrid") or {}
        if bridge.embeddings_path is not None and hybrid_cfg.get("enabled") is not False:
            for key, values in DEFAULT_HYBRID_GRID.items():
                effective_grid[key] = list(values)

    combos = build_grid_combinations(effective_grid)
    requests = prepare_requests_for(questions)
    runs = [{"id": f"cfg-{idx}", "retrieverOverrides": combo} for idx, combo in enumerate(combos)]
    run_outputs = bridge.prepare_runs(requests, runs)

    results: list[dict[str, Any]] = []
    for idx, combo in enumerate(combos):
        run_id = f"cfg-{idx}"
        scored = score_retrieval_items(questions, run_outputs[run_id], k=k)
        metrics = scored["metrics"]
        quality = _answerable_quality(metrics)
        abstention = float(metrics["abstentionAccuracy"])
        combined = round(0.5 * quality + 0.5 * abstention, 4)
        results.append(
            {
                "id": run_id,
                "overrides": combo,
                "answerableQuality": quality,
                "combinedScore": combined,
                "metrics": metrics,
                "bySlice": scored["bySlice"],
            }
        )

    results.sort(
        key=lambda entry: (
            -entry["combinedScore"],
            -entry["metrics"]["abstentionAccuracy"],
            -entry["answerableQuality"],
            -(entry["metrics"]["mrr"] or 0.0),
        )
    )
    pareto = _pareto_frontier(results)
    recommended = results[0] if results else None

    return {
        "version": 1,
        "kind": "threshold-sweep",
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "corpusSha256": corpus_sha(chunks),
        "grid": effective_grid,
        "totalConfigs": len(results),
        "recommended": (
            {
                "id": recommended["id"],
                "overrides": recommended["overrides"],
                "configSnippet": _config_snippet(recommended["overrides"]),
                "metrics": recommended["metrics"],
            }
            if recommended
            else None
        ),
        "paretoIds": [entry["id"] for entry in pareto],
        "results": results,
    }


def render_sweep_table(report: dict[str, Any], *, top: int = 10) -> str:
    """Render a compact ranked table of threshold sweep results and recommended config."""
    pareto_set = set(report.get("paretoIds") or [])
    lines = [
        f"threshold-sweep: {report['totalConfigs']} configs (Pareto frontier: {len(pareto_set)})",
        "rank  id      score   ans_q   abst    hit@k   mrr     overrides",
    ]
    for rank, entry in enumerate(report["results"][:top], start=1):
        m = entry["metrics"]
        hit_s = f"{m['hitAtK']:.3f}" if m.get("hitAtK") is not None else "  -  "
        mrr_s = f"{m['mrr']:.3f}" if m.get("mrr") is not None else "  -  "
        star = "*" if entry["id"] in pareto_set else " "
        ov = ", ".join(f"{k}={v}" for k, v in entry["overrides"].items())
        lines.append(
            f"{rank:>2}{star}   {entry['id']:<7} {entry['combinedScore']:.4f}  "
            f"{entry['answerableQuality']:.4f}  {m['abstentionAccuracy']:.4f}  "
            f"{hit_s}   {mrr_s}   {ov}"
        )
    rec = report.get("recommended")
    if rec:
        lines.append("")
        lines.append("Recommended config snippet:")
        lines.append(json.dumps(rec["configSnippet"], indent=2))
    return "\n".join(lines) + "\n"


def write_sweep_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
