"""Regression tests for all trainer and workflow audit findings."""

from __future__ import annotations

import builtins
import json
import sys
import tomllib
import types
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from local_rag_ft import benchmark, cli, diff, export_onnx, gate, q4f16, retrieval_eval, score, sweep, train_lora
from local_rag_ft.config import ConfigError


# --- Critical 5: LfmOnnxExportBackend.export with relative paths ---

def test_lfm_export_resolves_relative_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    captured: list[tuple[list[str], Path | None]] = []

    def fake_run(cmd: list[str], cwd: Path | None = None, **kwargs) -> None:
        captured.append((cmd, cwd))
        if cmd[:3] == ["uv", "run", "lfm2-export"]:
            out_dir = Path(cmd[cmd.index("--output-dir") + 1])
            (out_dir / "exports" / "model").mkdir(parents=True, exist_ok=True)

    backend = export_onnx.LfmOnnxExportBackend(
        runner=fake_run,
        checker=lambda cmd, **kw: export_onnx.LIQUID_ONNX_EXPORT_REV + "\n",
    )
    monkeypatch.setattr("local_rag_ft.export_onnx.finalize", lambda path, **kw: path)
    monkeypatch.setattr("local_rag_ft.export_onnx.layer_types_from_config", lambda path: ["conv"])

    req = export_onnx.ExportRequest(
        merged=Path("rel-merged"),
        work=Path("rel-work"),
        vendor=Path("rel-vendor"),
        base_model="LiquidAI/LFM2.5-1.2B",
    )
    result = backend.export(req)
    assert result.is_absolute()
    assert result == (tmp_path / "rel-work" / "exports" / "model").resolve()
    export_cmds = [cmd for cmd, _ in captured if cmd[:3] == ["uv", "run", "lfm2-export"]]
    assert len(export_cmds) == 1
    cmd = export_cmds[0]
    assert Path(cmd[3]).is_absolute()
    assert Path(cmd[cmd.index("--output-dir") + 1]).is_absolute()


# --- Critical 6: ONNX topological order in rewrite_cache_io_to_fp16 ---

def test_rewrite_cache_io_to_fp16_preserves_topological_order_with_internal_consumer() -> None:
    x_in = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    p_in = helper.make_tensor_value_info("past_key_values.0.key", TensorProto.FLOAT, [1, 4])
    p_out = helper.make_tensor_value_info("present.0.key", TensorProto.FLOAT, [1, 4])
    y_out = helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])

    # Node 1 produces present.0.key; Node 2 internally consumes present.0.key to produce logits.
    n1 = helper.make_node("Add", inputs=["x", "past_key_values.0.key"], outputs=["present.0.key"], name="add1")
    n2 = helper.make_node("Relu", inputs=["present.0.key"], outputs=["logits"], name="relu1")
    graph = helper.make_graph([n1, n2], "cache_consumer_graph", [x_in, p_in], [p_out, y_out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)

    changed = q4f16.rewrite_cache_io_to_fp16(model)
    assert changed == 2
    # Must remain valid ONNX with topological order intact (n2 reads present.0.key__fp32, not post-Cast fp16)
    onnx.checker.check_model(model)
    relu_node = next(n for n in model.graph.node if n.name == "relu1")
    assert list(relu_node.input) == ["present.0.key__fp32"]


# --- Critical 7: pyproject.toml includes onnx in export and optimum extras ---

def test_pyproject_includes_onnx_in_export_and_optimum_extras() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    assert any(dep.startswith("onnx>=") or dep == "onnx" for dep in extras["export"])
    assert any(dep.startswith("onnx>=") or dep == "onnx" for dep in extras["optimum"])


# --- Critical 8: train_lora BatchEncoding length filtering, dynamic bf16, assistant_only_loss ---

def test_fit_rows_handles_list_and_batch_encoding_dict() -> None:
    rows = [
        {"messages": [{"role": "user", "content": "short"}]},
        {"messages": [{"role": "user", "content": "way too long message"}]},
    ]

    class ListTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            return [1, 2] if messages[0]["content"] == "short" else [1] * 20

    class DictTokenizer:
        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
            ids = [1, 2] if messages[0]["content"] == "short" else [1] * 20
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    assert len(train_lora.fit_rows(rows, ListTokenizer(), max_len=10)) == 1
    assert len(train_lora.fit_rows(rows, DictTokenizer(), max_len=10)) == 1


def test_detect_precision_and_sft_config_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_torch = types.SimpleNamespace(
        bfloat16="bf16",
        float16="fp16",
        float32="fp32",
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            is_bf16_supported=lambda: False,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert train_lora._detect_precision() == (False, True)
    assert train_lora._preferred_dtype() == "fp16"

    recorded: list[dict] = []

    class FakeSFTConfig:
        def __init__(self, **kwargs):
            recorded.append(kwargs)

    monkeypatch.setitem(sys.modules, "trl", types.SimpleNamespace(SFTConfig=FakeSFTConfig))
    lora = {
        "epochs": 1,
        "batchSize": 1,
        "gradientAccumulation": 1,
        "learningRate": 1e-4,
        "maxSeqLength": 512,
    }
    train_lora._sft_config("/tmp/out", lora, seed=42)
    assert recorded[0]["bf16"] is False
    assert recorded[0]["fp16"] is True
    assert recorded[0].get("assistant_only_loss") is True


# --- High 3 (Python) & High 5: numeric grounding, word-boundary keyFacts, gate grounding ---

def test_citation_grounding_rejects_mixed_real_and_invented_numbers() -> None:
    chunks = [{"title": "Specs", "heading": "", "text": "The runtime supports 4 workers with 256 MB RAM."}]
    res = score.check_citation_grounding(
        "The runtime supports 4 workers and 9999 TB storage [1].",
        chunks,
    )
    assert res["groundedSentences"] == 0
    assert res["ungroundedSentences"] == 1
    assert res["ungroundedCitations"][0]["reason"] == "number-mismatch"


def test_fact_overlap_uses_word_boundaries_and_score_answer_uses_grounding() -> None:
    assert score.fact_overlap("This is a partial match.", ["art"]) == (0, 1)
    assert score.fact_overlap("This covers art history.", ["art"]) == (1, 1)

    chunks = [{"title": "Specs", "heading": "", "text": "The runtime supports 4 workers."}]
    rubric = score.Rubric(validate_passage_citations=True)
    bad_num = score.score_answer(
        expect="answer",
        answer="The runtime supports 4 workers and 9999 GPUs [1].",
        chunks=chunks,
        key_facts=["4 workers"],
        rubric=rubric,
    )
    assert bad_num.label == "invented"

    decision = gate.decide(
        fixed_items=[
            {
                "label": "faithful",
                "expect": "answer",
                "citationGrounding": {"citedSentences": 2, "groundedSentences": 1},
            }
        ],
        auto_items=[],
        previous_invented=0,
        min_citation_grounding_rate=0.8,
    )
    assert not decision.passed
    assert any("citation grounding rate" in r for r in decision.reasons)


# --- High 6 & Medium 5: eval-retrieval --json valid stdout & k <= 0 validation ---

def test_eval_retrieval_json_emits_only_valid_json_and_validates_k(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        retrieval_eval.score_retrieval_items([], [], k=0)
    with pytest.raises(ValueError, match="positive integer"):
        retrieval_eval.score_retrieval_items([], [], k=-2)

    fake_report = {
        "version": 1,
        "kind": "retrieval-eval",
        "metrics": {
            "total": 1,
            "answerableTotal": 1,
            "answerableCovered": 1,
            "labeledTotal": 0,
            "abstentionCorrect": 0,
            "refusalTotal": 0,
        },
        "items": [],
    }
    monkeypatch.setattr("local_rag_ft.cli._project", lambda args: types.SimpleNamespace(artifact=lambda name: tmp_path / name))
    monkeypatch.setattr("local_rag_ft.retrieval_eval.run_retrieval_eval", lambda project, k=None: fake_report)

    bad_args = types.SimpleNamespace(k=0, out=None, as_json=True)
    with pytest.raises(ConfigError, match="positive integer"):
        cli.cmd_eval_retrieval(bad_args)

    ok_args = types.SimpleNamespace(k=4, out=str(tmp_path / "r.json"), as_json=True)
    assert cli.cmd_eval_retrieval(ok_args) == 0
    stdout = capsys.readouterr().out
    parsed = json.loads(stdout)
    assert parsed["kind"] == "retrieval-eval"


# --- High 7: eval-diff does not fabricate wins across mixed relevantChunkIds ---

def test_eval_diff_mixed_relevant_chunk_ids_does_not_fabricate_win() -> None:
    baseline = {
        "kind": "retrieval-eval",
        "metrics": {"coverageRate": 1.0},
        "items": [{"id": "q1", "expect": "answer", "covered": True, "sourceIds": ["c1"]}],
    }
    candidate = {
        "kind": "retrieval-eval",
        "metrics": {"coverageRate": 1.0, "hitAtK": 1.0},
        "items": [
            {
                "id": "q1",
                "expect": "answer",
                "covered": True,
                "relevantChunkIds": ["c1"],
                "hitAtK": 1.0,
                "reciprocalRank": 1.0,
                "recallAtK": 1.0,
                "sourceIds": ["c1"],
            }
        ],
    }
    result = diff.diff_reports(baseline, candidate)
    assert result["wins"] == []
    assert result["regressions"] == []
    assert result["summary"]["unchanged"] == 1


# --- High 8: sweep._config_snippet nests boosters, hybrid, and fallback keys ---

def test_sweep_config_snippet_nests_all_key_groups() -> None:
    snippet = sweep._config_snippet({
        "coreTokenFloor": 0.3,
        "phraseBoost": 0.4,
        "titleCooccurrenceBoost": 0.25,
        "bm25Weight": 0.6,
        "rrfK": 45,
        "minPrefixLength": 5,
        "typoWeight": 0.5,
    })
    assert snippet == {
        "retriever": {
            "coreTokenFloor": 0.3,
            "fallback": {"minPrefixLength": 5, "typoWeight": 0.5},
            "hybrid": {"bm25Weight": 0.6, "rrfK": 45},
            "boosters": {"phraseBoost": 0.4, "titleCooccurrenceBoost": 0.25},
        }
    }


# --- High 9: benchmark._model_generator detects local ONNX dirs & raises explicit ImportError ---

def test_benchmark_detects_local_onnx_dir_and_raises_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    onnx_dir = tmp_path / "my-exported-model"
    (onnx_dir / "onnx").mkdir(parents=True)
    (onnx_dir / "onnx" / "model_q4.onnx").write_bytes(b"fake")

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("optimum"):
            raise ImportError("No module named 'optimum'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="optimum"):
        benchmark._model_generator(str(onnx_dir), {"maxNewTokens": 64})


# --- High 11: retrain-reusable.yml validates WORKDIR before rm -rf ---

def test_retrain_workflow_validates_workdir_before_rm() -> None:
    wf = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "retrain-reusable.yml"
    text = wf.read_text(encoding="utf-8")
    assert "realpath -m" in text
    assert 'Refusing to remove unsafe WORKDIR' in text
    assert 'rm -rf -- "$wd_real"' in text
