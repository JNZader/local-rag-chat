"""Evaluated-answer checkpoint selection.

Instead of selecting a LoRA checkpoint by lowest validation loss, evaluate
intermediate checkpoints through the grounded QA rubric and pick the one with
the strongest faithfulness and abstention profile.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from local_rag_ft.score import faithfulness_breakdown

CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")


@dataclass(frozen=True)
class CheckpointRanking:
    checkpoint: str
    step: int
    useful: int
    total: int
    invented: int
    refusals_broken: bool
    breakdown: dict[str, dict[str, int]]


@dataclass(frozen=True)
class CheckpointSelection:
    best: Path
    best_step: int
    rankings: tuple[CheckpointRanking, ...]


def checkpoint_step(path: Path) -> int:
    match = CHECKPOINT_PATTERN.match(path.name)
    return int(match.group(1)) if match else 0


def discover_checkpoints(checkpoints_dir: Path) -> list[Path]:
    """Return ``checkpoint-<step>`` directories ordered by ascending step."""
    if not checkpoints_dir.is_dir():
        return []
    found = [p for p in checkpoints_dir.iterdir() if p.is_dir() and CHECKPOINT_PATTERN.match(p.name)]
    found.sort(key=checkpoint_step)
    return found


def checkpoint_rank_key(report: dict[str, Any], step: int) -> tuple[int, int, int, int, int, int, int, int]:
    """Higher tuple is better: intact refusals > zero invented > useful > faithfulness."""
    fixed = report.get("fixed") or {}
    items = list(fixed.get("items") or [])
    breakdown = fixed.get("breakdown") or faithfulness_breakdown(items)
    refusals_ok = 0 if fixed.get("refusalsBroken") else 1
    invented = int(fixed.get("invented") or 0)
    useful = int(fixed.get("useful") or 0)
    overall = breakdown["overall"]
    answered = breakdown["answered"]
    refused = breakdown["refused"]
    return (
        refusals_ok,
        -invented,
        useful,
        int(overall["faithful"]),
        int(answered["faithful"]),
        int(refused["faithful"]),
        -int(overall["unsupported"]),
        step,
    )


def select_best_checkpoint(
    checkpoints_dir: Path,
    evaluate_checkpoint: Callable[[Path], dict[str, Any]],
    *,
    out_path: Path | None = None,
) -> CheckpointSelection:
    """Evaluate every checkpoint under ``checkpoints_dir`` and return the winner."""
    candidates = discover_checkpoints(checkpoints_dir)
    if not candidates:
        raise ValueError(f"no checkpoint-* directories found in {checkpoints_dir}")

    scored: list[tuple[tuple[int, ...], Path, CheckpointRanking]] = []
    for ckpt in candidates:
        step = checkpoint_step(ckpt)
        report = evaluate_checkpoint(ckpt)
        fixed = report.get("fixed") or {}
        items = list(fixed.get("items") or [])
        breakdown = fixed.get("breakdown") or faithfulness_breakdown(items)
        ranking = CheckpointRanking(
            checkpoint=str(ckpt),
            step=step,
            useful=int(fixed.get("useful") or 0),
            total=int(fixed.get("total") or len(items)),
            invented=int(fixed.get("invented") or 0),
            refusals_broken=bool(fixed.get("refusalsBroken")),
            breakdown=breakdown,
        )
        scored.append((checkpoint_rank_key(report, step), ckpt, ranking))

    scored.sort(key=lambda entry: entry[0], reverse=True)
    _, best_path, best_ranking = scored[0]
    rankings = tuple(entry[2] for entry in scored)

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "best": str(best_path),
            "bestStep": best_ranking.step,
            "rankings": [
                {
                    "checkpoint": r.checkpoint,
                    "step": r.step,
                    "useful": r.useful,
                    "total": r.total,
                    "invented": r.invented,
                    "refusalsBroken": r.refusals_broken,
                    "breakdown": r.breakdown,
                }
                for r in rankings
            ],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return CheckpointSelection(best=best_path, best_step=best_ranking.step, rankings=rankings)
