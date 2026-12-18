"""Apply the gate, then export and publish. A rejection uploads nothing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

from local_rag_ft.config import Project
from local_rag_ft.gate import GateDecision, decide

PreviousReport = Callable[[str, str], dict[str, Any] | None]
ExportFn = Callable[[Project], Path]
PublishFn = Callable[[Project, Path, dict[str, Any], str], str]


class GateRejected(SystemExit):
    """Raised when the gate blocks publishing."""


def previous_invented(previous: dict[str, Any] | None) -> int | None:
    if previous is None:
        return None
    fixed = previous.get("fixed")
    if isinstance(fixed, dict) and isinstance(fixed.get("invented"), int):
        return fixed["invented"]
    return None


def run_gate(
    project: Project,
    report: dict[str, Any],
    *,
    previous_report: PreviousReport,
    min_useful: int | None = None,
    min_useful_ratio: float | None = None,
    min_citation_grounding_rate: float | None = None,
) -> tuple[GateDecision, dict[str, Any]]:
    """Decide and record the outcome inside the report. CLI/env overrides beat config."""
    settings = project.gate
    floor = min_useful if min_useful is not None else settings["minUseful"]
    ratio = min_useful_ratio if min_useful_ratio is not None else settings["minUsefulRatio"]
    if min_useful is not None and min_useful_ratio is None:
        ratio = None
    grounding_floor = (
        min_citation_grounding_rate
        if min_citation_grounding_rate is not None
        else settings.get("minCitationGroundingRate")
    )
    manifest = project.manifest()
    previous_revision = str(report.get("previousRevision") or manifest["revision"])
    repo = str(report.get("repoId") or project.hf_repo)
    previous = previous_invented(previous_report(repo, previous_revision))
    decision = decide(
        fixed_items=list(report["fixed"]["items"]),
        auto_items=list(report["auto"]["items"]),
        previous_invented=previous,
        min_useful=floor,
        min_useful_ratio=ratio,
        max_auto_invented=int(settings["maxAutoInvented"]),
        require_refusals=bool(settings["requireRefusals"]),
        min_citation_grounding_rate=grounding_floor,
    )
    report["gate"] = {
        "passed": decision.passed,
        "reasons": list(decision.reasons),
        "previousInvented": previous,
        "requiredUseful": decision.required_useful,
        "useful": decision.useful,
        "total": decision.total,
        "invented": decision.invented,
    }
    return decision, report


def apply_gate(
    project: Project,
    *,
    previous_report: PreviousReport,
    min_useful: int | None = None,
    min_useful_ratio: float | None = None,
    min_citation_grounding_rate: float | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    path = report_path or Path(os.environ.get("FT_REPORT", str(project.report_path)))
    report = json.loads(path.read_text(encoding="utf-8"))
    decision, report = run_gate(
        project,
        report,
        previous_report=previous_report,
        min_useful=min_useful,
        min_useful_ratio=min_useful_ratio,
        min_citation_grounding_rate=min_citation_grounding_rate,
    )
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if not decision.passed:
        raise GateRejected("gate rejected: " + "; ".join(decision.reasons))
    print(f"gate passed: useful {decision.useful}/{decision.total} (required {decision.required_useful})")
    return report


def run_pipeline(
    project: Project,
    *,
    previous_report: PreviousReport,
    export: ExportFn,
    publish: PublishFn,
    min_useful: int | None = None,
    min_useful_ratio: float | None = None,
    min_citation_grounding_rate: float | None = None,
) -> str:
    """gate -> export-onnx -> publish. Returns the published revision."""
    report = apply_gate(
        project,
        previous_report=previous_report,
        min_useful=min_useful,
        min_useful_ratio=min_useful_ratio,
        min_citation_grounding_rate=min_citation_grounding_rate,
    )
    model_dir = export(project)
    repo = os.environ.get("FT_REPO") or str(report.get("repoId") or project.hf_repo)
    revision = publish(project, model_dir, report, repo)
    project.revision_path.parent.mkdir(parents=True, exist_ok=True)
    project.revision_path.write_text(revision + "\n", encoding="utf-8")
    print(revision)
    return revision
