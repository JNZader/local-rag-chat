import json
from datetime import datetime, timezone

from local_rag_ft.bump import bump


def test_bump_updates_the_manifest_and_keeps_other_keys(tmp_path):
    manifest = tmp_path / "small-model.json"
    manifest.write_text(json.dumps({"id": "a/b", "revision": "main", "dtype": "q4f16", "baseModel": "x/y", "publishedAt": None, "note": "keep"}))
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"fixed": {"useful": 9, "total": 12}}))
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    result = bump("ft-abc-202601020304", report, manifest, export_backend="optimum", now=when)
    saved = json.loads(manifest.read_text())
    assert saved == result
    assert saved["revision"] == "ft-abc-202601020304"
    assert saved["publishedAt"] == "2026-01-02T03:04:05Z"
    assert saved["usefulScore"] == 9 and saved["fixedTotal"] == 12
    assert saved["exportBackend"] == "optimum"
    assert saved["note"] == "keep" and saved["id"] == "a/b"
    assert manifest.read_text().endswith("}\n")


def test_bump_does_not_invent_an_export_backend(tmp_path):
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"id": "a/b", "revision": "main"}))
    report = tmp_path / "r.json"
    report.write_text(json.dumps({"fixed": {"useful": 1, "total": 1}}))
    assert "exportBackend" not in bump("r1", report, manifest)
