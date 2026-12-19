"""Regression tests for Carbon audit findings across trainer and workflow."""

from __future__ import annotations

import json
import re
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

from local_rag_ft import benchmark
from local_rag_ft.bump import bump
from local_rag_ft.config import ConfigError, validate_config
from local_rag_ft.dataset import build_dataset
from local_rag_ft.publish import revision_for
from local_rag_ft.score import check_citation_grounding, extract_passage_citations, has_invented_url
from local_rag_ft.sweep import DEFAULT_BM25_GRID, run_threshold_sweep


K8S_CHUNK = {
    "id": "k8s-1",
    "locale": "en",
    "kind": "doc",
    "slug": "kubernetes",
    "href": "/docs/kubernetes",
    "title": "Kubernetes Guide",
    "heading": "Pods",
    "citation": "Kubernetes Guide — Pods",
    "text": "Kubernetes orchestrates containers in pods and manages deployments across nodes.",
}


def test_high1_and_medium6_commonmark_xss_links_and_balanced_parens():
    chunks = [
        {
            "id": "api-1",
            "href": "/docs/api(v2)",
            "text": "See /docs/api(v2) and /docs/(auth)/login for details.",
            "title": "API",
            "heading": None,
            "citation": "API",
        }
    ]
    assert has_invented_url("[here]( javascript:alert(1))", chunks) is True
    assert has_invented_url('[here](javascript:alert(1) "hover")', chunks) is True
    assert has_invented_url("[here](<javascript:alert(1)>)", chunks) is True
    assert has_invented_url("[Start [1]](javascript:alert(1))", chunks) is True
    assert has_invented_url("Visit [API](/docs/api(v2)) and [Login](/docs/(auth)/login).", chunks) is False


def test_high2_post_period_citation_checked_against_preceding_sentence():
    bad_num = check_citation_grounding(
        "Bitcoin cost 999999 dollars on Mars yesterday. [1]",
        [K8S_CHUNK],
    )
    assert bad_num["groundingRate"] == 0.0
    assert bad_num["ungroundedSentences"] == 1
    assert bad_num["ungroundedCitations"][0]["reason"] == "number-mismatch"

    bad_lex = check_citation_grounding(
        "Bitcoin traded on Mars yesterday. [1]",
        [K8S_CHUNK],
    )
    assert bad_lex["groundingRate"] == 0.0
    assert bad_lex["ungroundedCitations"][0]["reason"] == "low-overlap"

    good = check_citation_grounding(
        "Kubernetes orchestrates containers in pods. [1]",
        [K8S_CHUNK],
    )
    assert good["groundingRate"] == 1.0


def test_medium3_sweep_skips_hybrid_grid_when_hybrid_disabled(project):
    project.config.setdefault("retriever", {})["hybrid"] = {
        "enabled": False,
        "embeddingsPath": "emb.json",
    }
    captured_runs: list[dict] = []

    class FakeBridge:
        embeddings_path = Path("emb.json")

        def prepare_runs(self, requests, runs):
            captured_runs.extend(runs)
            return {
                run["id"]: [{"id": req["id"], "kind": "canned", "reason": "no-evidence", "chunks": []} for req in requests]
                for run in runs
            }

    run_threshold_sweep(project, bridge=FakeBridge())
    expected_combos = 1
    for values in DEFAULT_BM25_GRID.values():
        expected_combos *= len(values)
    assert len(captured_runs) == expected_combos


def test_medium5_and_medium7_code_segments_and_4_backtick_fences():
    code_answer = (
        "Use `[/a-z]+` and see:\n"
        "````md\n"
        "foo [9] and [/regex] and [bad](https://evil.test)\n"
        "````\n"
        "Outside [1] and `inline [9]`.\n"
        "~~~js\n"
        "const r = [/a-z]+; // [9]\n"
        "~~~"
    )
    assert has_invented_url(code_answer, []) is False
    assert extract_passage_citations(code_answer) == [1]


def test_medium9_dataset_removes_position_1_bias_deterministically(project):
    project.config.setdefault("prompt", {})["citationStyle"] = "passage"
    chunks = [
        {
            "id": f"en:doc:s{i}:0",
            "locale": "en",
            "kind": "doc",
            "slug": f"s{i}",
            "href": f"/p/s{i}",
            "title": f"Topic {i}",
            "heading": f"Section {i}",
            "citation": f"Topic {i}",
            "text": f"Topic {i} explains unique concept{i} in detail.",
        }
        for i in range(8)
    ]

    def render(items):
        return {it["id"]: ("sys", it["query"]) for it in items}

    split1 = build_dataset(project, chunks, render=render)
    split2 = build_dataset(project, chunks, render=render)
    answers = [e for e in (*split1.train, *split1.heldout) if e.kind == "answer"]
    positions = set()
    for ex in answers:
        m = re.search(r"\[(\d+)\]$", ex.answer)
        assert m is not None
        pos = int(m.group(1))
        positions.add(pos)
        target_id = ex.id.split(":")[1:5]
        expected_chunk_id = ":".join(target_id)
        assert ex.chunks[pos - 1]["id"] == expected_chunk_id
    assert len(positions) > 1
    assert [e.answer for e in split1.train] == [e.answer for e in split2.train]


def test_medium10_bump_updates_manifest_variants_revisions(tmp_path):
    manifest_path = tmp_path / "small-model.json"
    report_path = tmp_path / "eval-report.json"
    manifest_path.write_text(
        json.dumps(
            {
                "id": "org/model-ONNX",
                "revision": "old-main",
                "dtype": "auto",
                "baseModel": "base/m",
                "publishedAt": None,
                "variants": {
                    "q4": {"revision": "old-q4", "file": "onnx/model_q4.onnx"},
                    "q4f16": {"revision": "old-f16", "file": "onnx/model_q4f16.onnx"},
                },
            }
        ),
        encoding="utf-8",
    )
    report_path.write_text(json.dumps({"fixed": {"useful": 5, "total": 5}}), encoding="utf-8")
    updated = bump("rev-new-123", report_path, manifest_path)
    assert updated["revision"] == "rev-new-123"
    assert updated["variants"]["q4"]["revision"] == "rev-new-123"
    assert updated["variants"]["q4f16"]["revision"] == "rev-new-123"


def test_low3_benchmark_onnx_generation_parity_and_merged_onnx_dir(tmp_path, monkeypatch):
    onnx_dir = tmp_path / "onnx-model"
    (onnx_dir / "onnx").mkdir(parents=True)
    (onnx_dir / "onnx" / "model_q4.onnx").write_bytes(b"fake")
    captured_template_kwargs: list[dict] = []
    captured_generate_kwargs: list[dict] = []

    class FakeTensor:
        shape = (1, 2)
        def __getitem__(self, item):
            return self

    class FakeTokenizer:
        eos_token_id = 0
        def apply_chat_template(self, messages, **kwargs):
            captured_template_kwargs.append(kwargs)
            return {"input_ids": FakeTensor()}
        def decode(self, ids, skip_special_tokens=True):
            return "decoded"

    class FakeORTModel:
        def generate(self, **kwargs):
            captured_generate_kwargs.append(kwargs)
            return [[0, 1, 2]]

    fake_optimum = types.ModuleType("optimum")
    fake_ort = types.ModuleType("optimum.onnxruntime")
    fake_ort.ORTModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeORTModel())
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: FakeTokenizer())
    monkeypatch.setitem(sys.modules, "optimum", fake_optimum)
    monkeypatch.setitem(sys.modules, "optimum.onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    gen = benchmark._model_generator(
        str(onnx_dir),
        {"maxNewTokens": 64, "repetitionPenalty": 1.15},
    )
    assert gen("sys", "q") == "decoded"
    assert captured_template_kwargs[0].get("enable_thinking") is False
    assert captured_generate_kwargs[0].get("repetition_penalty") == 1.15


def test_low5_validate_config_strict_gate_checks():
    base = {"locales": {"default": "en", "supported": ["en"]}}
    with pytest.raises(ConfigError, match="trainer.gate must be an object"):
        validate_config({**base, "trainer": {"gate": "bad"}})
    with pytest.raises(ConfigError, match="minUseful"):
        validate_config({**base, "trainer": {"gate": {"minUseful": True}}})
    with pytest.raises(ConfigError, match="minUsefulRatio"):
        validate_config({**base, "trainer": {"gate": {"minUsefulRatio": True}}})
    with pytest.raises(ConfigError, match="minCitationGroundingRate"):
        validate_config({**base, "trainer": {"gate": {"minCitationGroundingRate": True}}})
    with pytest.raises(ConfigError, match="minCitationGroundingRate"):
        validate_config({**base, "trainer": {"gate": {"minCitationGroundingRate": 1.5}}})
    validate_config({**base, "trainer": {"gate": {"minCitationGroundingRate": 0.8}}})


def test_low8_publish_revision_has_second_precision():
    t1 = datetime(2026, 3, 4, 5, 6, 1, tzinfo=timezone.utc)
    t2 = datetime(2026, 3, 4, 5, 6, 2, tzinfo=timezone.utc)
    r1 = revision_for("a" * 64, t1)
    r2 = revision_for("a" * 64, t2)
    assert r1 != r2
    assert r1.endswith("20260304050601")
    assert r2.endswith("20260304050602")


def test_low4_and_low10_workflow_and_readme_hygiene():
    repo_root = Path(__file__).resolve().parents[3]
    readme = (repo_root / "packages" / "trainer" / "README.md").read_text(encoding="utf-8")
    assert "optimum[exporters]" not in readme
    assert "optimum[onnxruntime]" in readme

    wf = (repo_root / ".github" / "workflows" / "retrain-reusable.yml").read_text(encoding="utf-8")
    assert wf.index("gh pr list") < wf.index("git push")
    assert "--force-with-lease" in wf
    assert 'node "%s/packages/runtime/dist/cli/bridge.js"' in wf
    assert "train publish export optimum" in wf

    publish = (repo_root / ".github" / "workflows" / "publish-runtime.yml").read_text(encoding="utf-8")
    assert publish.index("npm run build") < publish.index("npm test")
    assert "npm install -g npm@latest" in publish
    assert "runtime-v" in publish
    package = (repo_root / "packages" / "runtime" / "package.json").read_text(encoding="utf-8")
    assert '"prepublishOnly": "npm run typecheck && npm run build && npm test"' in package


def test_low9_train_lora_cleans_up_eval_tmp_in_finally(tmp_path, monkeypatch, project):
    import local_rag_ft.train_lora as tl

    target = tmp_path / "merged"
    ckpt = target / "checkpoints" / "checkpoint-10"
    ckpt.mkdir(parents=True)
    eval_tmp = target / "_eval_tmp"

    class FakeCuda:
        @staticmethod
        def is_available():
            return True
        @staticmethod
        def get_device_name():
            return "FakeGPU"
        @staticmethod
        def get_device_capability():
            return (8, 0)
        @staticmethod
        def manual_seed_all(seed):
            pass

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = FakeCuda
    fake_torch.manual_seed = lambda seed: None
    fake_torch.use_deterministic_algorithms = lambda *a, **kw: None
    fake_torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(deterministic=False))
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **kw: object())
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "unsloth", None)
    monkeypatch.setattr(tl, "read_rows", lambda p: [{"messages": []}])
    monkeypatch.setattr(tl, "fit_rows", lambda rows, tok, max_len, **kwargs: rows)
    monkeypatch.setattr(tl, "_train_trl", lambda proj, kept, tgt: None)
    monkeypatch.setattr(tl, "_merge_adapter_checkpoint", lambda base, src, dst: dst.mkdir(parents=True, exist_ok=True))

    import local_rag_ft.checkpoints as ckpt_mod
    import local_rag_ft.evaluate as eval_mod

    monkeypatch.setattr(eval_mod, "hf_generator", lambda p, g, **kwargs: (lambda s, q: "ok"))
    monkeypatch.setattr(eval_mod, "run_eval", lambda proj, generate: {"fixed": {"useful": 1, "total": 1, "invented": 0, "refusalsBroken": False, "items": []}})

    def fake_select(ckpts_dir, eval_fn, out_path):
        eval_fn(ckpt)
        assert eval_tmp.exists()
        return types.SimpleNamespace(best=ckpt, best_step=10)

    monkeypatch.setattr(ckpt_mod, "select_best_checkpoint", fake_select)
    tl.train(project, out=target, select_by_eval=True)
    assert not eval_tmp.exists()
