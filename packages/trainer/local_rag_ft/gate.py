"""Publish gate. A failure leaves the previous Hugging Face revision in place."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

USEFUL_LABELS = {"faithful", "refusal-correct"}
DEFAULT_MIN_USEFUL_RATIO = 2 / 3


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    reasons: tuple[str, ...]
    useful: int
    invented: int
    refusals_broken: bool
    total: int = 0
    required_useful: int = 0


def useful_count(items: list[dict[str, Any]]) -> int:
    return sum(1 for item in items if item.get("label") in USEFUL_LABELS)


def invented_count(items: list[dict[str, Any]]) -> int:
    return sum(1 for item in items if item.get("label") == "invented")


def refusals_broken(items: list[dict[str, Any]]) -> bool:
    return any(
        item.get("expect") == "refusal" and item.get("label") != "refusal-correct" for item in items
    )


def required_useful(total: int, min_useful: int | None, min_ratio: float | None) -> int:
    """Smallest useful count that passes for ``total`` questions.

    Both thresholds apply when both are set. With neither set, two thirds of
    the questions must be useful.
    """
    if min_useful is None and min_ratio is None:
        min_ratio = DEFAULT_MIN_USEFUL_RATIO
    required = 0
    if min_useful is not None:
        required = max(required, min_useful)
    if min_ratio is not None:
        required = max(required, math.ceil(round(min_ratio * total, 6)))
    return required


def citation_grounding_rate(items: list[dict[str, Any]]) -> float | None:
    cited = 0
    grounded = 0
    for item in items:
        cg = item.get("citationGrounding")
        if isinstance(cg, dict):
            cited += int(cg.get("citedSentences") or 0)
            grounded += int(cg.get("groundedSentences") or 0)
    if cited == 0:
        return None
    return grounded / cited


def decide(
    *,
    fixed_items: list[dict[str, Any]],
    auto_items: list[dict[str, Any]],
    previous_invented: int | None,
    min_useful: int | None = None,
    min_useful_ratio: float | None = None,
    max_auto_invented: int = 0,
    require_refusals: bool = True,
    min_citation_grounding_rate: float | None = None,
) -> GateDecision:
    total = len(fixed_items)
    useful = useful_count(fixed_items)
    invented = invented_count(fixed_items)
    broken = refusals_broken(fixed_items)
    auto_invented = invented_count(auto_items)
    needed = required_useful(total, min_useful, min_useful_ratio)
    reasons: list[str] = []
    if total == 0:
        reasons.append("no evaluation questions were scored")
    if useful < needed:
        reasons.append(f"useful score {useful}/{total} is below the required {needed}")
    if require_refusals and broken:
        reasons.append("an expected refusal was not labelled refusal-correct")
    if previous_invented is not None and invented > previous_invented:
        reasons.append(f"invented {invented} exceeds {previous_invented} from the published model")
    if auto_invented > max_auto_invented:
        reasons.append(f"questions about changed content with an invented URL: {auto_invented}")
    if min_citation_grounding_rate is not None:
        rate = citation_grounding_rate(fixed_items)
        if rate is None:
            if min_citation_grounding_rate > 0 and any(
                item.get("expect") == "answer" for item in fixed_items
            ):
                reasons.append(
                    f"citation grounding rate unavailable (0 cited sentences) is below the required {min_citation_grounding_rate:.3f}"
                )
        elif rate < min_citation_grounding_rate:
            reasons.append(
                f"citation grounding rate {rate:.3f} is below the required {min_citation_grounding_rate:.3f}"
            )
    return GateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        useful=useful,
        invented=invented,
        refusals_broken=broken,
        total=total,
        required_useful=needed,
    )
