import json
from pathlib import Path

import pytest

from local_rag_ft.bridge import Bridge
from local_rag_ft.evaluate import run_eval, score_prepared, summarize, write_report
from local_rag_ft.pipeline import GateRejected, apply_gate, previous_invented, run_gate, run_pipeline
from local_rag_ft.score import Rubric


class StubBridge(Bridge):
    """Mimics the Node bridge's gates without launching it."""

    def __init__(self):
        super().__init__(["unused"], Path("c.json"), Path("k.json"))
        self.requests = []

    def prepare(self, requests):
        self.requests = requests
        prepared = []
        for item in requests:
            if item["query"] == "hello":
                prepared.append({"id": item["id"], "kind": "canned", "text": "GREETING_X", "chunks": []})
            elif "address" in item["query"] or "world cup" in item["query"]:
                prepared.append({"id": item["id"], "kind": "canned", "text": "NO_EVIDENCE_X", "chunks": []})
            else:
                chunk = {"id": "en:doc:widgets:0", "href": "/products/widgets", "text": "Widgets are reusable components with a CLI.", "title": "Widgets", "heading": None, "citation": "W"}
                prepared.append({"id": item["id"], "kind": "generate", "system": "S", "question": "Q", "chunks": [chunk]})
        return prepared


def answer_generator(system, question):
    return "<think>x</think>Reusable components with a CLI and background jobs. [Widgets](/products/widgets)"


def test_score_prepared_uses_canned_text_without_a_model():
    question = {"id": "g", "expect": "greeting", "query": "hello", "locale": "en", "keyFacts": []}
    result = score_prepared(question, {"kind": "canned", "text": "GREETING_X"}, None, Rubric(greeting_sentinel="GREETING_X"))
    assert result["label"] == "faithful" and result["canned"] is True


def test_score_prepared_needs_a_generator_for_model_turns():
    question = {"id": "q", "expect": "answer", "query": "q", "locale": "en", "keyFacts": ["x"]}
    with pytest.raises(RuntimeError, match="needs the model"):
        score_prepared(question, {"kind": "generate", "system": "s", "question": "q", "chunks": []}, None)


def test_run_eval_scores_every_fixed_question_and_the_changed_chunks(project):
    previous = [{"id": "en:doc:widgets:0", "href": "/products/widgets", "text": "old", "title": "Widgets", "heading": "Overview"}]
    bridge = StubBridge()
    report = run_eval(project, generate=answer_generator, bridge=bridge, previous=lambda repo, rev: previous)
    fixed = report["fixed"]
    assert fixed["total"] == 5  # no fixed-size limit
    labels = {item["id"]: item["label"] for item in fixed["items"]}
    assert labels["widgets-en"] == "faithful"
    assert labels["gadgets-en"] == "faithful"
    assert labels["price-en"] == "refusal-correct"  # the canned no-evidence sentinel is a refusal
    assert labels["greeting-en"] == "faithful"
    assert report["auto"]["total"] >= 1
    assert all(item["id"].startswith("auto:") for item in report["auto"]["items"])
    assert report["decoding"] == "greedy"
    assert report["repoId"] == "acme/docs-chat-ONNX"
    assert len(report["corpusSha256"]) == 64
    assert len(bridge.requests) == fixed["total"] + report["auto"]["total"]


def test_run_eval_without_a_previous_corpus_has_no_auto_questions(project):
    report = run_eval(project, generate=answer_generator, bridge=StubBridge(), previous=lambda repo, rev: None)
    assert report["auto"]["total"] == 0


def test_write_report_round_trips(tmp_path, project):
    report = run_eval(project, generate=answer_generator, bridge=StubBridge(), previous=lambda r, v: None)
    write_report(report, tmp_path / "out" / "report.json")
    assert json.loads((tmp_path / "out" / "report.json").read_text())["fixed"]["total"] == 5


def item(label, expect="answer"):
    return {"expect": expect, "label": label}


def report_with(fixed, auto=()):
    return {"repoId": "acme/docs-chat-ONNX", "previousRevision": "main", "fixed": summarize(list(fixed)), "auto": summarize(list(auto))}


def write_report_file(project, report):
    project.report_path.parent.mkdir(parents=True, exist_ok=True)
    project.report_path.write_text(json.dumps(report), encoding="utf-8")


def test_previous_invented_reads_the_published_report():
    assert previous_invented(None) is None
    assert previous_invented({"fixed": {"invented": 2}}) == 2
    assert previous_invented({"fixed": {}}) is None


def test_run_gate_records_the_decision_with_a_ratio_threshold(project):
    report = report_with([item("faithful")] * 3 + [item("partial")] * 2)
    decision, saved = run_gate(project, report, previous_report=lambda r, v: {"fixed": {"invented": 0}})
    assert decision.passed  # configured ratio 0.6 -> 3 of 5
    assert saved["gate"]["requiredUseful"] == 3 and saved["gate"]["previousInvented"] == 0
    assert not run_gate(project, report_with([item("faithful")] * 2 + [item("partial")] * 3), previous_report=lambda r, v: None)[0].passed


def test_cli_overrides_beat_the_config(project):
    report = report_with([item("faithful")] * 3 + [item("partial")] * 2)
    assert not run_gate(project, report, previous_report=lambda r, v: None, min_useful=4)[0].passed
    assert run_gate(project, report, previous_report=lambda r, v: None, min_useful=2)[0].passed
    assert not run_gate(project, report, previous_report=lambda r, v: None, min_useful_ratio=0.9)[0].passed


def test_apply_gate_writes_the_report_and_raises_on_rejection(project):
    write_report_file(project, report_with([item("partial")] * 5))
    with pytest.raises(GateRejected, match="below the required"):
        apply_gate(project, previous_report=lambda r, v: None)
    saved = json.loads(project.report_path.read_text())
    assert saved["gate"]["passed"] is False


def test_pipeline_runs_gate_export_then_publish_and_records_the_revision(project):
    write_report_file(project, report_with([item("faithful")] * 5))
    calls = []

    def export(p):
        calls.append("export")
        return project.export_dir

    def publish(p, model_dir, report, repo):
        calls.append(("publish", repo, report["gate"]["passed"]))
        return "ft-abc-202601010000"

    revision = run_pipeline(project, previous_report=lambda r, v: None, export=export, publish=publish)
    assert revision == "ft-abc-202601010000"
    assert calls == ["export", ("publish", "acme/docs-chat-ONNX", True)]
    assert project.revision_path.read_text().strip() == revision


def test_a_rejected_gate_never_exports_or_publishes(project):
    write_report_file(project, report_with([item("invented")] * 5))
    calls = []
    with pytest.raises(GateRejected):
        run_pipeline(
            project,
            previous_report=lambda r, v: None,
            export=lambda p: calls.append("export"),
            publish=lambda *a: calls.append("publish"),
        )
    assert calls == []
    assert not project.revision_path.exists()


def test_ft_repo_environment_variable_selects_the_target_repo(project, monkeypatch):
    write_report_file(project, report_with([item("faithful")] * 5))
    monkeypatch.setenv("FT_REPO", "someone/else")
    seen = []
    run_pipeline(project, previous_report=lambda r, v: None, export=lambda p: p.export_dir, publish=lambda p, d, r, repo: seen.append(repo) or "rev")
    assert seen == ["someone/else"]
