"""The five local-GPU portfolio presets must load and pass trainer checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from local_rag_ft.config import Project
from local_rag_ft.export_onnx import check_backend_compat
from local_rag_ft.publish import license_info

ADAPTER = Path(__file__).resolve().parents[3] / "examples" / "portfolio-adapter"
MODELS = ADAPTER / "models"

PRESETS = {
    "qwen2.5-0.5b-instruct": {
        "baseModel": "Qwen/Qwen2.5-0.5B-Instruct",
        "hfRepo": "JNZader/portfolio-chat-qwen2.5-0.5b-instruct-ONNX",
        "license": "apache-2.0",
        "fold": False,
    },
    "qwen3-0.6b": {
        "baseModel": "Qwen/Qwen3-0.6B",
        "hfRepo": "JNZader/portfolio-chat-qwen3-0.6b-ONNX",
        "license": "apache-2.0",
        "fold": False,
    },
    "gemma-3-270m-it": {
        "baseModel": "google/gemma-3-270m-it",
        "hfRepo": "JNZader/portfolio-chat-gemma-3-270m-it-ONNX",
        "license": "gemma",
        "fold": False,
    },
    "smollm2-135m-instruct": {
        "baseModel": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "hfRepo": "JNZader/portfolio-chat-smollm2-135m-instruct-ONNX",
        "license": "apache-2.0",
        "fold": False,
    },
    "picolm-v4-85m-instruct": {
        "baseModel": "aethertp/PicoLM-V4-85M-Instruct",
        "hfRepo": "JNZader/portfolio-chat-picolm-v4-85m-instruct-ONNX",
        "license": "apache-2.0",
        "fold": True,
    },
}

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LFM_DEFAULTS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


def load_preset(slug: str) -> Project:
    folder = MODELS / slug
    return Project.load(
        config_path=folder / "rag-chat.config.json",
        manifest_path=folder / "small-model.json",
        corpus_path=ADAPTER / "corpus.sample.json",
        eval_questions_path=ADAPTER / "eval-questions.json",
        workdir=folder / "artifacts-unused",
    )


@pytest.mark.parametrize("slug", sorted(PRESETS))
def test_preset_loads_and_matches_architecture(slug: str) -> None:
    expected = PRESETS[slug]
    project = load_preset(slug)
    manifest = project.manifest()
    assert project.base_model == expected["baseModel"]
    assert project.export_backend == "optimum"
    check_backend_compat(project.export_backend, project.base_model)
    assert project.hf_repo == expected["hfRepo"]
    assert manifest["id"] == expected["hfRepo"]
    assert manifest["baseModel"] == expected["baseModel"]
    assert manifest["exportBackend"] == "optimum"
    assert project.lora["targetModules"] == LORA_TARGETS
    assert project.lora["targetModules"] != LFM_DEFAULTS
    assert "out_proj" not in project.lora["targetModules"]
    license_id = license_info(project)["id"]
    assert license_id == expected["license"]
    labels = (project.config.get("browser") or {}).get("downloadLabels") or {}
    assert labels.get("q4f16") and labels.get("q4")
    generation = (project.config.get("browser") or {}).get("generation") or {}
    assert generation.get("enableThinking") is False
    assert project.generation["enableThinking"] is False
    assert project.fold_system_into_user is expected["fold"]
    raw = json.loads((MODELS / slug / "rag-chat.config.json").read_text(encoding="utf-8"))
    assert raw["trainer"]["lora"]["targetModules"] == LORA_TARGETS
    assert raw["trainer"]["publish"]["license"]["id"] == expected["license"]
    browser_fold = bool((raw.get("browser") or {}).get("foldSystemIntoUser"))
    trainer_fold = bool((raw.get("trainer") or {}).get("foldSystemIntoUser"))
    assert browser_fold is expected["fold"]
    assert trainer_fold is expected["fold"]
    assert browser_fold is trainer_fold


def test_preset_hf_repos_are_distinct() -> None:
    repos = [item["hfRepo"] for item in PRESETS.values()]
    assert len(repos) == len(set(repos))
    assert all(repo.startswith("JNZader/") for repo in repos)


def test_gemma_preset_keeps_the_gemma_license() -> None:
    project = load_preset("gemma-3-270m-it")
    info = license_info(project)
    assert info["id"] == "gemma"
    assert "gemma" in info["link"]
