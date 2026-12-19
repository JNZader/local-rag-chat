import json

import pytest

from local_rag_ft.config import ConfigError, Project


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def test_loads_consumer_files_and_resolves_trainer_settings(project):
    assert project.default_locale == "en"
    assert project.locales == ["en", "es"]
    assert project.seed == 7
    assert project.export_backend == "optimum"
    assert project.base_model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert project.hf_repo == "acme/docs-chat-ONNX"
    assert project.lora["epochs"] == 1
    assert project.lora["rank"] == 16  # default kept
    assert project.refusal_text("es") == "No tengo una fuente publicada sobre eso."
    assert project.refusal_text("zz") == "I have no published source for that."
    assert project.sentinels == {"noEvidence": "NO_EVIDENCE_X", "greeting": "GREETING_X", "unavailable": "UNAVAILABLE"}
    assert project.greeting_reply("es").startswith("Hola")
    assert project.greeting_reply("fr") != ""


def test_missing_or_invalid_files_raise_config_error(workspace):
    with pytest.raises(ConfigError, match="not found"):
        Project.load(config_path=workspace / "nope.json")
    (workspace / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        Project.load(config_path=workspace / "bad.json")


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"locales": None}, "locales"),
        ({"locales": {"default": "fr", "supported": ["en"]}}, "listed"),
        ({"locales": {"default": "en", "supported": []}}, "non-empty"),
        ({"trainer": {"exportBackend": "magic"}}, "exportBackend"),
        ({"trainer": {"gate": {"minUsefulRatio": 2}}}, "minUsefulRatio"),
        ({"trainer": {"gate": {"minUseful": -1}}}, "minUseful"),
        ({"trainer": []}, "'trainer'"),
        ({"trainer": {"foldSystemIntoUser": "false"}}, "foldSystemIntoUser"),
        ({"browser": {"generation": {"enableThinking": "false"}}}, "enableThinking"),
    ],
)
def test_config_validation(workspace, patch, message):
    data = json.loads((workspace / "rag-chat.config.json").read_text())
    data.update(patch)
    write(workspace / "bad.json", data)
    with pytest.raises(ConfigError, match=message):
        Project.load(config_path=workspace / "bad.json")


def test_manifest_requires_identity_fields(project):
    write(project.manifest_path, {"id": "x"})
    with pytest.raises(ConfigError, match="revision"):
        project.manifest()


def test_export_backend_defaults_follow_the_base_model(project):
    data = dict(project.config)
    data["trainer"] = {}
    project.config = data
    assert project.export_backend == "optimum"
    write(project.manifest_path, {**project.manifest(), "baseModel": "LiquidAI/LFM2.5-350M"})
    assert project.export_backend == "lfm-onnx-export"
    write(project.manifest_path, {**project.manifest(), "exportBackend": "optimum"})
    assert project.export_backend == "optimum"


def test_base_model_can_be_overridden_in_the_trainer_section(project):
    project.config["trainer"]["baseModel"] = "LiquidAI/LFM2.5-350M"
    assert project.base_model == "LiquidAI/LFM2.5-350M"


def test_explicit_absolute_gate_floor_replaces_the_default_ratio(project):
    project.config["trainer"]["gate"] = {"minUseful": 3}
    assert project.gate["minUseful"] == 3
    assert project.gate["minUsefulRatio"] is None
    project.config["trainer"]["gate"] = {"minUseful": 3, "minUsefulRatio": 0.5}
    assert project.gate["minUsefulRatio"] == 0.5


def test_refusal_ratio_bounds(project):
    project.config["trainer"]["refusalRatio"] = 1.5
    with pytest.raises(ConfigError):
        project.refusal_ratio


def test_artifact_paths_live_under_the_workdir(project):
    assert project.train_path.parent == project.workdir
    assert project.merged_dir.name == "merged"
    assert project.report_path.name == "eval-report.json"
