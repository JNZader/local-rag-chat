"""Write the published revision into the consumer's small-model.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def bump(
    revision: str,
    report_path: Path,
    manifest_path: Path,
    *,
    export_backend: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Update revision, publish time and gate score. Other manifest keys are kept."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest["revision"] = revision
    manifest["publishedAt"] = (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest["usefulScore"] = report["fixed"]["useful"]
    manifest["fixedTotal"] = report["fixed"]["total"]
    if export_backend:
        manifest["exportBackend"] = export_backend
    variants = manifest.get("variants")
    if isinstance(variants, dict):
        for entry in variants.values():
            if isinstance(entry, dict):
                entry["revision"] = revision
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
