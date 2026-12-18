from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from local_rag_ft.checkpoints import discover_checkpoints, select_best_checkpoint
from local_rag_ft.evaluate import run_eval
from local_rag_ft.gate import decide
from local_rag_ft.judge import JudgeResult, OpenAICompatibleJudge, parse_judge_response
from local_rag_ft.score import classify_faithfulness, faithfulness_breakdown, slice_kind


def test_faithfulness_classification_and_slice_breakdown():
    items = [
        {"expect": "answer", "label": "faithful"},
        {"expect": "answer", "label": "partial"},
        {"expect": "answer", "label": "invented"},
        {"expect": "answer", "label": "refusal-wrong"},
        {"expect": "refusal", "label": "refusal-correct"},
        {"expect": "refusal", "label": "refusal-wrong"},
        {"expect": "greeting", "label": "faithful"},
    ]
    assert slice_kind("answer") == "answered"
    assert slice_kind("greeting") == "answered"
    assert slice_kind("refusal") == "refused"

    assert classify_faithfulness("answer", "faithful") == "faithful"
    assert classify_faithfulness("answer", "refusal-wrong") == "non_answer"
    assert classify_faithfulness("answer", "partial") == "unsupported"
    assert classify_faithfulness("refusal", "refusal-correct") == "faithful"
    assert classify_faithfulness("refusal", "refusal-wrong") == "unsupported"

    bd = faithfulness_breakdown(items)
    assert bd["answered"] == {"total": 5, "faithful": 2, "unsupported": 2, "non_answer": 1}
    assert bd["refused"] == {"total": 2, "faithful": 1, "unsupported": 1, "non_answer": 0}
    assert bd["overall"] == {"total": 7, "faithful": 3, "unsupported": 3, "non_answer": 1}


def test_select_best_checkpoint_ranks_by_evaluated_answers_not_step(tmp_path: Path):
    ckpts = tmp_path / "checkpoints"
    (ckpts / "checkpoint-100").mkdir(parents=True)
    (ckpts / "checkpoint-200").mkdir(parents=True)
    (ckpts / "checkpoint-300").mkdir(parents=True)
    (ckpts / "notes").mkdir()

    found = discover_checkpoints(ckpts)
    assert [p.name for p in found] == ["checkpoint-100", "checkpoint-200", "checkpoint-300"]

    reports = {
        "checkpoint-100": {
            "fixed": {
                "total": 4,
                "useful": 2,
                "invented": 0,
                "refusalsBroken": False,
                "items": [
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "answer", "label": "partial"},
                    {"expect": "answer", "label": "refusal-wrong"},
                    {"expect": "refusal", "label": "refusal-correct"},
                ],
            }
        },
        # Best evaluated answers: intact refusals, 0 invented, 4/4 useful
        "checkpoint-200": {
            "fixed": {
                "total": 4,
                "useful": 4,
                "invented": 0,
                "refusalsBroken": False,
                "items": [
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "refusal", "label": "refusal-correct"},
                ],
            }
        },
        # Later checkpoint (lower training loss) overfit and broke a refusal
        "checkpoint-300": {
            "fixed": {
                "total": 4,
                "useful": 3,
                "invented": 0,
                "refusalsBroken": True,
                "items": [
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "answer", "label": "faithful"},
                    {"expect": "refusal", "label": "refusal-wrong"},
                ],
            }
        },
    }

    out = tmp_path / "checkpoint-selection.json"
    selection = select_best_checkpoint(ckpts, lambda p: reports[p.name], out_path=out)
    assert selection.best.name == "checkpoint-200"
    assert selection.best_step == 200
    assert [r.step for r in selection.rankings] == [200, 100, 300]

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["bestStep"] == 200
    assert len(saved["rankings"]) == 3


def test_parse_judge_response_and_openai_compatible_judge_mocked():
    parsed = parse_judge_response('{"verdict": "faithful", "reason": "Supported by source"}', model="test-m")
    assert parsed == JudgeResult(verdict="faithful", reason="Supported by source", model="test-m")

    fenced = parse_judge_response('~~~json\n{"verdict": "non_answer", "reason": "Refused"}\n~~~'.replace("~", "`"))
    assert fenced.verdict == "non_answer"

    with pytest.raises(ValueError):
        parse_judge_response('{"verdict": "maybe", "reason": "bad"}')

    judge = OpenAICompatibleJudge(base_url="https://mock.local/v1", api_key="sk-test", model="judge-1")
    fake_body = json.dumps(
        {"choices": [{"message": {"content": '{"verdict": "faithful", "reason": "Matches source"}'}}]}
    ).encode("utf-8")

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    with patch("urllib.request.urlopen", return_value=_FakeResp(fake_body)) as mock_open:
        res = judge({"expect": "answer", "query": "What are widgets?"}, "Widgets are reusable.", [])
    assert res == JudgeResult(verdict="faithful", reason="Matches source", model="judge-1")
    assert mock_open.call_count == 1


def test_run_eval_includes_breakdown_and_optional_judge_preserves_gate(project):
    calls: list[str] = []

    def fake_judge(question, answer, chunks):
        calls.append(question["id"])
        return JudgeResult(verdict="faithful", reason="ok", model="mock-judge")

    report = run_eval(
        project,
        generate=lambda _s, _q: "Widgets are reusable components with a CLI and HTTP API [Widgets](/products/widgets).",
        previous=None,
        judge=fake_judge,
    )
    fixed = report["fixed"]
    assert "breakdown" in fixed
    assert set(fixed["breakdown"].keys()) == {"answered", "refused", "overall"}
    assert fixed["breakdown"]["overall"]["total"] == fixed["total"]
    assert "judgeBreakdown" in fixed
    assert len(calls) == fixed["total"]
    for item in fixed["items"]:
        assert item["slice"] in {"answered", "refused"}
        assert item["faithfulness"] in {"faithful", "unsupported", "non_answer"}
        assert item["judge"]["model"] == "mock-judge"

    # Deterministic gate still works unchanged on the report items
    decision = decide(fixed_items=fixed["items"], auto_items=report["auto"]["items"], previous_invented=0)
    assert decision.total == fixed["total"]
