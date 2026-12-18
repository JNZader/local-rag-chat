"""Paired question-by-question diff between two evaluation or retrieval reports."""

from __future__ import annotations

from typing import Any


def _is_retrieval_report(report: dict[str, Any]) -> bool:
    if report.get("kind") == "retrieval-eval":
        return True
    return "fixed" not in report and isinstance(report.get("items"), list) and "metrics" in report


def _extract_items(report: dict[str, Any]) -> list[dict[str, Any]]:
    if _is_retrieval_report(report):
        return list(report.get("items") or [])
    fixed = report.get("fixed") or {}
    return list(fixed.get("items") or [])


def _full_rank(item: dict[str, Any]) -> tuple[int, int, int, float]:
    faith = str(item.get("faithfulness") or "")
    label = str(item.get("label") or "")
    faith_score = 2 if faith == "faithful" else (1 if faith == "non_answer" else 0)
    not_invented = 0 if label == "invented" else 1
    matched = int(item.get("matchedFacts") or 0)
    grounding = float((item.get("citationGrounding") or {}).get("groundingRate", 1.0))
    return (faith_score, not_invented, matched, grounding)


def _compare_retrieval_pair(b_item: dict[str, Any], c_item: dict[str, Any]) -> int:
    expect = str(c_item.get("expect") or b_item.get("expect") or "answer")
    if expect == "refusal":
        b_val = 1.0 if b_item.get("abstentionCorrect") else 0.0
        c_val = 1.0 if c_item.get("abstentionCorrect") else 0.0
        return 1 if c_val > b_val else (-1 if c_val < b_val else 0)
    both_labeled = bool(b_item.get("relevantChunkIds")) and bool(c_item.get("relevantChunkIds"))
    if both_labeled:
        b_key = (
            float(b_item.get("hitAtK") or 0.0),
            float(b_item.get("reciprocalRank") or 0.0),
            float(b_item.get("recallAtK") or 0.0),
            1.0 if b_item.get("covered") else 0.0,
        )
        c_key = (
            float(c_item.get("hitAtK") or 0.0),
            float(c_item.get("reciprocalRank") or 0.0),
            float(c_item.get("recallAtK") or 0.0),
            1.0 if c_item.get("covered") else 0.0,
        )
    else:
        b_key = (1.0 if b_item.get("covered") else 0.0,)
        c_key = (1.0 if c_item.get("covered") else 0.0,)
    return 1 if c_key > b_key else (-1 if c_key < b_key else 0)


def _source_diff(base_ids: list[str], cand_ids: list[str]) -> dict[str, list[str]]:
    base_set = set(base_ids)
    cand_set = set(cand_ids)
    return {
        "added": [sid for sid in cand_ids if sid not in base_set],
        "removed": [sid for sid in base_ids if sid not in cand_set],
    }


def _snapshot(item: dict[str, Any], retrieval: bool) -> dict[str, Any]:
    if retrieval:
        return {
            "decision": item.get("decision"),
            "covered": item.get("covered"),
            "hitAtK": item.get("hitAtK"),
            "reciprocalRank": item.get("reciprocalRank"),
            "recallAtK": item.get("recallAtK"),
            "abstentionCorrect": item.get("abstentionCorrect"),
            "sourceIds": list(item.get("sourceIds") or []),
        }
    cg = item.get("citationGrounding") or {}
    return {
        "label": item.get("label"),
        "faithfulness": item.get("faithfulness"),
        "matchedFacts": item.get("matchedFacts"),
        "factCount": item.get("factCount"),
        "citationGroundingRate": cg.get("groundingRate"),
        "ungroundedSentences": cg.get("ungroundedSentences"),
        "sourceIds": list(item.get("sourceIds") or []),
    }


def _aggregate_delta(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    retrieval: bool,
) -> dict[str, Any]:
    if retrieval:
        bm = baseline.get("metrics") or {}
        cm = candidate.get("metrics") or {}
        delta: dict[str, Any] = {}
        for key in ("coverageRate", "hitAt1", "hitAtK", "mrr", "recallAtK", "abstentionAccuracy", "falsePositiveRate"):
            bv = bm.get(key)
            cv = cm.get(key)
            if isinstance(bv, (int, float)) and isinstance(cv, (int, float)):
                delta[key] = round(cv - bv, 4)
        return delta
    bf = baseline.get("fixed") or {}
    cf = candidate.get("fixed") or {}
    bcg = (bf.get("citationGrounding") or {}).get("groundingRate")
    ccg = (cf.get("citationGrounding") or {}).get("groundingRate")
    out: dict[str, Any] = {
        "useful": int(cf.get("useful") or 0) - int(bf.get("useful") or 0),
        "invented": int(cf.get("invented") or 0) - int(bf.get("invented") or 0),
        "refusalsBroken": {
            "baseline": bool(bf.get("refusalsBroken")),
            "candidate": bool(cf.get("refusalsBroken")),
        },
    }
    if isinstance(bcg, (int, float)) and isinstance(ccg, (int, float)):
        out["citationGroundingRate"] = round(ccg - bcg, 4)
    return out


def diff_reports(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
) -> dict[str, Any]:
    """Pair two reports by question id and list exact wins, regressions, and sourceIds diffs."""
    retrieval = _is_retrieval_report(baseline_report) or _is_retrieval_report(candidate_report)
    base_items = {str(item["id"]): item for item in _extract_items(baseline_report)}
    cand_items = {str(item["id"]): item for item in _extract_items(candidate_report)}

    common_ids = [qid for qid in base_items if qid in cand_items]
    added_ids = [qid for qid in cand_items if qid not in base_items]
    removed_ids = [qid for qid in base_items if qid not in cand_items]

    wins: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    unchanged: list[str] = []
    source_changes: list[dict[str, Any]] = []

    for qid in common_ids:
        b_item = base_items[qid]
        c_item = cand_items[qid]
        if retrieval:
            cmp = _compare_retrieval_pair(b_item, c_item)
        else:
            b_rank = _full_rank(b_item)
            c_rank = _full_rank(c_item)
            cmp = 1 if c_rank > b_rank else (-1 if c_rank < b_rank else 0)
        b_sources = list(b_item.get("sourceIds") or [])
        c_sources = list(c_item.get("sourceIds") or [])
        sdiff = _source_diff(b_sources, c_sources)
        q_slice = c_item.get("questionSlice") or b_item.get("questionSlice") or (
            c_item.get("slice") if retrieval else None
        )
        entry = {
            "id": qid,
            "expect": c_item.get("expect") or b_item.get("expect"),
            "slice": q_slice,
            "query": c_item.get("query") or b_item.get("query"),
            "baseline": _snapshot(b_item, retrieval),
            "candidate": _snapshot(c_item, retrieval),
            "sourceDiff": sdiff,
        }
        if cmp > 0:
            wins.append(entry)
        elif cmp < 0:
            regressions.append(entry)
        else:
            unchanged.append(qid)
        if b_sources != c_sources:
            source_changes.append(entry)

    return {
        "version": 1,
        "kind": "retrieval-eval" if retrieval else "full-eval",
        "summary": {
            "paired": len(common_ids),
            "wins": len(wins),
            "regressions": len(regressions),
            "unchanged": len(unchanged),
            "sourceChanges": len(source_changes),
            "added": len(added_ids),
            "removed": len(removed_ids),
            "aggregateDelta": _aggregate_delta(baseline_report, candidate_report, retrieval),
        },
        "wins": wins,
        "regressions": regressions,
        "sourceChanges": source_changes,
        "addedIds": added_ids,
        "removedIds": removed_ids,
    }


def render_diff_text(diff: dict[str, Any]) -> str:
    """Format a concise human-readable question-by-question diff summary."""
    s = diff["summary"]
    lines = [
        f"eval-diff ({diff['kind']}): paired={s['paired']} wins={s['wins']} "
        f"regressions={s['regressions']} unchanged={s['unchanged']} source_changes={s['sourceChanges']}",
        f"aggregate delta: {s['aggregateDelta']}",
    ]
    if diff["addedIds"]:
        lines.append(f"added ids: {', '.join(diff['addedIds'])}")
    if diff["removedIds"]:
        lines.append(f"removed ids: {', '.join(diff['removedIds'])}")

    def _fmt_entry(tag: str, entry: dict[str, Any]) -> str:
        sl = f" [{entry['slice']}]" if entry.get("slice") else ""
        b = entry["baseline"]
        c = entry["candidate"]
        if diff["kind"] == "retrieval-eval":
            verdict = f"{b.get('decision')} (hit={b.get('hitAtK')}, abs={b.get('abstentionCorrect')}) -> {c.get('decision')} (hit={c.get('hitAtK')}, abs={c.get('abstentionCorrect')})"
        else:
            verdict = f"{b.get('label')}/{b.get('faithfulness')} -> {c.get('label')}/{c.get('faithfulness')}"
        sd = entry["sourceDiff"]
        src = f" sources +{sd['added']} -{sd['removed']}" if (sd["added"] or sd["removed"]) else ""
        return f"  {tag} {entry['id']}{sl}: {verdict}{src}"

    if diff["wins"]:
        lines.append("Wins:")
        lines.extend(_fmt_entry("+", entry) for entry in diff["wins"])
    if diff["regressions"]:
        lines.append("Regressions:")
        lines.extend(_fmt_entry("-", entry) for entry in diff["regressions"])
    return "\n".join(lines) + "\n"
