import json
from pathlib import Path

import pytest

from local_rag_ft.config import LIQUID_ONNX_EXPORT_REV, ConfigError
from local_rag_ft.export_onnx import (
    BACKENDS,
    ExportError,
    ExportRequest,
    LfmOnnxExportBackend,
    OptimumBackend,
    check_backend_compat,
    drop_intermediates,
    export_merged,
    layer_types_from_config,
    lfm_export_command,
    optimum_export_command,
    patch_config,
    select_backend,
)


def request(tmp_path: Path, **extra) -> ExportRequest:
    return ExportRequest(merged=tmp_path / "merged", work=tmp_path / "work", vendor=tmp_path / "vendor", base_model="x/y", **extra)


def test_pinned_liquid_commit():
    assert LIQUID_ONNX_EXPORT_REV == "5ae758991464f2acd77c4ba5b654a9f32dbd60ea"


def test_backend_selection():
    assert isinstance(select_backend("lfm-onnx-export"), LfmOnnxExportBackend)
    assert isinstance(select_backend("optimum"), OptimumBackend)
    assert set(BACKENDS) == {"lfm-onnx-export", "optimum"}
    with pytest.raises(ConfigError, match="unknown exportBackend"):
        select_backend("tflite")


@pytest.mark.parametrize(
    "backend, model, ok",
    [
        ("lfm-onnx-export", "LiquidAI/LFM2.5-350M", True),
        ("lfm-onnx-export", "Qwen/Qwen2.5-0.5B-Instruct", False),
        ("optimum", "Qwen/Qwen2.5-0.5B-Instruct", True),
        ("optimum", "LiquidAI/LFM2.5-350M", False),
    ],
)
def test_backend_must_match_the_architecture(backend, model, ok):
    if ok:
        check_backend_compat(backend, model)
    else:
        with pytest.raises(ConfigError):
            check_backend_compat(backend, model)


def test_command_construction(tmp_path):
    lfm = lfm_export_command(request(tmp_path, output_name="chat", block_size=32))
    assert lfm[:4] == ["uv", "run", "lfm2-export", str(tmp_path / "merged")]
    assert lfm[lfm.index("--output-name") + 1] == "chat"
    assert lfm[lfm.index("--precision") + 1] == "q4"
    assert lfm[lfm.index("--block-size") + 1] == "32"
    optimum = optimum_export_command(request(tmp_path), tmp_path / "out")
    assert optimum[:4] == ["optimum-cli", "export", "onnx", "--model"]
    assert "text-generation-with-past" in optimum
    assert optimum[-1] == str(tmp_path / "out")


def test_layer_types_from_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"layer_types": ["conv", "full_attention"]}))
    assert layer_types_from_config(tmp_path) == ["conv", "full_attention"]
    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 3}))
    assert layer_types_from_config(tmp_path) == ["full_attention"] * 3
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(ExportError):
        layer_types_from_config(tmp_path)


def test_patch_config_and_drop_intermediates(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"transformers.js_config": {"kv_cache_dtype": {"q4": "float32"}}}))
    patch_config(tmp_path)
    js = json.loads((tmp_path / "config.json").read_text())["transformers.js_config"]
    assert js["use_external_data_format"] is True
    assert js["kv_cache_dtype"] == {"q4": "float32", "q4f16": "float16", "fp16": "float16"}
    for name in ("model.onnx", "model_q4.onnx", "model_fp16.onnx_data"):
        (tmp_path / name).write_text("x")
    drop_intermediates(tmp_path)
    assert [p.name for p in tmp_path.glob("*.onnx*")] == ["model_q4.onnx"]


class Recorder:
    def __init__(self, head=LIQUID_ONNX_EXPORT_REV):
        self.calls = []
        self.head = head

    def run(self, command, **kwargs):
        self.calls.append((command, kwargs))

    def check_output(self, command, **kwargs):
        return self.head + "\n"


def test_lfm_backend_clones_checks_out_the_pin_and_verifies_head(tmp_path):
    recorder = Recorder()
    backend = LfmOnnxExportBackend(runner=recorder.run, checker=recorder.check_output)
    vendor = backend.ensure_exporter(tmp_path / "vendor")
    commands = [call[0] for call in recorder.calls]
    assert commands[0][:2] == ["git", "clone"]
    assert ["git", "checkout", LIQUID_ONNX_EXPORT_REV] in commands
    assert ["uv", "sync"] in commands
    assert vendor == tmp_path / "vendor" / "onnx-export"


def test_lfm_backend_refuses_a_moved_head(tmp_path):
    recorder = Recorder(head="deadbeef")
    backend = LfmOnnxExportBackend(runner=recorder.run, checker=recorder.check_output)
    with pytest.raises(ExportError, match="deadbeef"):
        backend.ensure_exporter(tmp_path / "vendor")


def test_lfm_backend_hides_the_gpu_from_the_exporter(tmp_path, monkeypatch):
    recorder = Recorder()
    backend = LfmOnnxExportBackend(runner=recorder.run, checker=recorder.check_output)
    model_dir = tmp_path / "work" / "exports" / "model"

    def fake_finalize(path, **kwargs):
        assert path == model_dir
        assert kwargs["backend"] == "lfm-onnx-export"
        assert kwargs["extra_manifest"]["exporterRevision"] == LIQUID_ONNX_EXPORT_REV
        return path

    monkeypatch.setattr("local_rag_ft.export_onnx.finalize", fake_finalize)
    monkeypatch.setattr("local_rag_ft.export_onnx.layer_types_from_config", lambda path: ["conv"])
    original = recorder.run

    def run(command, **kwargs):
        original(command, **kwargs)
        if command[:3] == ["uv", "run", "lfm2-export"]:
            model_dir.mkdir(parents=True, exist_ok=True)

    backend.runner = run
    assert backend.export(request(tmp_path)) == model_dir
    export_call = next(call for call in recorder.calls if call[0][:3] == ["uv", "run", "lfm2-export"])
    assert export_call[1]["env"]["CUDA_VISIBLE_DEVICES"] == ""


def test_optimum_backend_moves_graphs_into_onnx_and_quantizes(tmp_path, monkeypatch):
    seen = {}

    def runner(command, **kwargs):
        out = Path(command[-1])
        (out / "model.onnx").write_text("graph")
        (out / "model.onnx_data").write_text("data")
        (out / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
        (out / "tokenizer.json").write_text("{}")

    def fake_finalize(path, **kwargs):
        seen.update(kwargs)
        seen["files"] = sorted(p.name for p in (path / "onnx").iterdir())
        return path

    backend = OptimumBackend(runner=runner)
    monkeypatch.setattr(backend, "quantize_q4", lambda src, dest, block: dest.write_text(f"q4:{block}"))
    monkeypatch.setattr("local_rag_ft.export_onnx.finalize", fake_finalize)
    result = backend.export(request(tmp_path, block_size=64))
    assert result == tmp_path / "work" / "exports" / "model"
    assert seen["files"] == ["model.onnx", "model.onnx_data", "model_q4.onnx"]
    assert (result / "tokenizer.json").exists()
    assert seen["layer_types"] == ["full_attention", "full_attention"]
    assert seen["backend"] == "optimum" and seen["block_size"] == 64


def test_optimum_backend_fails_when_no_graph_is_written(tmp_path):
    backend = OptimumBackend(runner=lambda command, **kwargs: None)
    with pytest.raises(ExportError, match="model.onnx"):
        backend.export(request(tmp_path))


def test_export_merged_follows_the_project_backend(project, monkeypatch):
    captured = {}

    class Fake:
        name = "fake"

        def export(self, req):
            captured["req"] = req
            return req.work

    assert project.export_backend == "optimum"
    out = export_merged(project, backend=Fake())
    assert out == project.export_dir
    assert captured["req"].base_model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert captured["req"].merged == project.merged_dir
    assert captured["req"].output_name == "model"


def test_export_merged_rejects_an_incompatible_backend(project):
    project.config["trainer"]["exportBackend"] = "lfm-onnx-export"
    with pytest.raises(ConfigError, match="only supports LFM"):
        export_merged(project, backend=OptimumBackend())
