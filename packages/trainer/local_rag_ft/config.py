"""Consumer-driven configuration.

Everything the trainer needs comes from four consumer files:

* ``rag-chat.config.json``  shared with the runtime; the ``trainer`` section is ours
* ``corpus.json``            the chunks the retriever searches
* ``eval-questions.json``    any number of fixed evaluation questions
* ``small-model.json``       the manifest the browser reads and ``bump`` updates
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXPORT_BACKENDS = ("lfm-onnx-export", "optimum")

DEFAULT_REFUSAL = "I have no published source for that."
DEFAULT_SENTINELS = {
    "noEvidence": "NO_EVIDENCE",
    "greeting": "GREETING",
    "unavailable": "UNAVAILABLE",
}
DEFAULT_GREETING_REPLY = {
    "en": "Hi. Ask me about the published material.",
    "es": "Hola. Preguntame sobre el material publicado.",
}
DEFAULT_REFUSAL_REASONS = ("price", "email", "off_topic", "prompt_injection", "cross_project")

DEFAULT_LORA = {
    "rank": 16,
    "alpha": 16,
    "dropout": 0.0,
    "epochs": 3,
    "maxSeqLength": 2048,
    "learningRate": 2e-4,
    "batchSize": 1,
    "gradientAccumulation": 8,
    "targetModules": ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"],
}
DEFAULT_GATE = {
    "minUseful": None,
    "minUsefulRatio": 2 / 3,
    "maxAutoInvented": 0,
    "requireRefusals": True,
    "minCitationGroundingRate": None,
}
DEFAULT_GENERATION = {"maxNewTokens": 320, "repetitionPenalty": 1.1, "enableThinking": False}

TRAIN_FILE = "train.jsonl"
HELDOUT_FILE = "heldout.jsonl"
MERGED_DIR = "merged"
REPORT_FILE = "eval-report.json"
EXPORT_DIR = "onnx-export"
REVISION_FILE = "revision.txt"
VENDOR_DIR = "vendor"
PROMPTS_FILE = "prompts.json"
PREPARED_FILE = "prepared.json"

# LiquidONNX commit whose `lfm2-export` still writes a Transformers.js graph
# (past_conv / past_key_values, GatherBlockQuantized, symmetric MatMulNBits,
# block size 32). Later commits write onnxruntime-genai folders, which
# transformers.js cannot load.
LIQUID_ONNX_EXPORT_REV = "5ae758991464f2acd77c4ba5b654a9f32dbd60ea"
LIQUID_ONNX_EXPORT_REPO = "https://github.com/Liquid4All/onnx-export.git"
ONNXRUNTIME_FLOAT16_MIN = "1.30.0"


class ConfigError(ValueError):
    """A consumer file is missing or malformed."""


def parse_strict_bool(value: Any, label: str) -> bool:
    """Accept only real booleans. Strings such as ``\"false\"`` are rejected."""
    if isinstance(value, bool):
        return value
    raise ConfigError(f"{label} must be a boolean, got {value!r}")


def read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigError(f"{label} not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{label} is not valid JSON ({path}): {exc}") from exc


def _merge(defaults: dict[str, Any], override: Any) -> dict[str, Any]:
    merged = dict(defaults)
    if isinstance(override, dict):
        merged.update({key: value for key, value in override.items() if value is not None or key in defaults})
    return merged


@dataclass
class Project:
    """Resolved view of the consumer files plus the working directory."""

    config_path: Path
    manifest_path: Path
    corpus_path: Path
    eval_questions_path: Path
    workdir: Path
    config: dict[str, Any] = field(default_factory=dict)

    # ---- loading -------------------------------------------------------

    @classmethod
    def load(
        cls,
        *,
        config_path: str | Path = "rag-chat.config.json",
        manifest_path: str | Path = "small-model.json",
        corpus_path: str | Path = "corpus.json",
        eval_questions_path: str | Path = "eval-questions.json",
        workdir: str | Path = "artifacts",
    ) -> Project:
        config_file = Path(config_path)
        config = read_json(config_file, "config")
        validate_config(config)
        return cls(
            config_path=config_file,
            manifest_path=Path(manifest_path),
            corpus_path=Path(corpus_path),
            eval_questions_path=Path(eval_questions_path),
            workdir=Path(workdir),
            config=config,
        )

    # ---- sections ------------------------------------------------------

    @property
    def trainer(self) -> dict[str, Any]:
        section = self.config.get("trainer")
        return section if isinstance(section, dict) else {}

    @property
    def default_locale(self) -> str:
        return str(self.config["locales"]["default"])

    @property
    def locales(self) -> list[str]:
        return [str(item) for item in self.config["locales"]["supported"]]

    def manifest(self) -> dict[str, Any]:
        data = read_json(self.manifest_path, "small-model manifest")
        if not isinstance(data, dict):
            raise ConfigError(f"{self.manifest_path} must be an object")
        for key in ("id", "revision", "baseModel"):
            if not isinstance(data.get(key), str) or not data[key]:
                raise ConfigError(f"{self.manifest_path} needs a non-empty {key!r}")
        return data

    @property
    def base_model(self) -> str:
        configured = self.trainer.get("baseModel")
        if isinstance(configured, str) and configured:
            return configured
        return str(self.manifest()["baseModel"])

    @property
    def export_backend(self) -> str:
        configured = self.trainer.get("exportBackend")
        if configured is None:
            manifest = self.manifest() if self.manifest_path.exists() else {}
            configured = manifest.get("exportBackend")
        if configured is None:
            return "lfm-onnx-export" if "lfm" in self.base_model.lower() else "optimum"
        if configured not in EXPORT_BACKENDS:
            raise ConfigError(
                f"trainer.exportBackend must be one of {', '.join(EXPORT_BACKENDS)}, got {configured!r}"
            )
        return str(configured)

    @property
    def seed(self) -> int:
        return int(self.trainer.get("seed", 42))

    @property
    def refusal_ratio(self) -> float:
        ratio = float(self.trainer.get("refusalRatio", 0.25))
        if not 0 < ratio < 1:
            raise ConfigError("trainer.refusalRatio must be between 0 and 1")
        return ratio

    @property
    def refusal_reasons(self) -> tuple[str, ...]:
        reasons = self.trainer.get("refusalReasons", DEFAULT_REFUSAL_REASONS)
        return tuple(str(reason) for reason in reasons)

    @property
    def lora(self) -> dict[str, Any]:
        return _merge(DEFAULT_LORA, self.trainer.get("lora"))

    @property
    def gate(self) -> dict[str, Any]:
        override = self.trainer.get("gate") or {}
        merged = _merge(DEFAULT_GATE, override)
        if override.get("minUseful") is not None and "minUsefulRatio" not in override:
            # An explicit absolute floor replaces the default ratio.
            merged["minUsefulRatio"] = None
        return merged

    @property
    def generation(self) -> dict[str, Any]:
        browser = self.config.get("browser") or {}
        merged = dict(DEFAULT_GENERATION)
        merged.update(
            {
                key: value
                for key, value in (browser.get("generation") or {}).items()
                if key in DEFAULT_GENERATION
            }
        )
        merged.update(self.trainer.get("evalGeneration") or {})
        merged["enableThinking"] = parse_strict_bool(
            merged.get("enableThinking", False),
            "enableThinking",
        )
        return merged

    @property
    def fold_system_into_user(self) -> bool:
        if "foldSystemIntoUser" in self.trainer:
            return parse_strict_bool(self.trainer.get("foldSystemIntoUser"), "trainer.foldSystemIntoUser")
        browser = self.config.get("browser") or {}
        if isinstance(browser, dict) and "foldSystemIntoUser" in browser:
            return parse_strict_bool(browser.get("foldSystemIntoUser"), "browser.foldSystemIntoUser")
        return False

    @property
    def export_settings(self) -> dict[str, Any]:
        return _merge({"outputName": "model", "blockSize": 32}, self.trainer.get("export"))

    @property
    def hf_repo(self) -> str:
        """FT_REPO env var, then trainer.hfRepo, then the manifest id."""
        return str(os.environ.get("FT_REPO") or self.trainer.get("hfRepo") or self.manifest()["id"])

    # ---- texts ---------------------------------------------------------

    def refusal_text(self, locale: str | None = None) -> str:
        table = (self.config.get("prompt") or {}).get("refusal") or {}
        return str(table.get(locale or self.default_locale) or table.get(self.default_locale) or DEFAULT_REFUSAL)

    def refusal_texts(self) -> list[str]:
        table = (self.config.get("prompt") or {}).get("refusal") or {}
        texts = [str(text) for text in table.values() if str(text).strip()]
        return texts or [DEFAULT_REFUSAL]

    @property
    def sentinels(self) -> dict[str, str]:
        merged = dict(DEFAULT_SENTINELS)
        merged.update((self.config.get("sentinels") or {}))
        return {key: str(value) for key, value in merged.items()}

    def greeting_reply(self, locale: str) -> str:
        replies = (self.config.get("greeting") or {}).get("replies") or {}
        return str(
            replies.get(locale)
            or DEFAULT_GREETING_REPLY.get(locale)
            or replies.get(self.default_locale)
            or DEFAULT_GREETING_REPLY["en"]
        )

    def greeting_words(self) -> list[str]:
        words = (self.config.get("greeting") or {}).get("words")
        flat: list[str] = []
        if isinstance(words, list):
            flat.extend(str(word) for word in words)
        elif isinstance(words, dict):
            for entries in words.values():
                flat.extend(str(word) for word in entries)
        return flat

    # ---- artifact paths -----------------------------------------------

    def artifact(self, name: str) -> Path:
        return self.workdir / name

    @property
    def train_path(self) -> Path:
        return self.artifact(TRAIN_FILE)

    @property
    def heldout_path(self) -> Path:
        return self.artifact(HELDOUT_FILE)

    @property
    def merged_dir(self) -> Path:
        return self.artifact(MERGED_DIR)

    @property
    def report_path(self) -> Path:
        return self.artifact(REPORT_FILE)

    @property
    def export_dir(self) -> Path:
        return self.artifact(EXPORT_DIR)

    @property
    def revision_path(self) -> Path:
        return self.artifact(REVISION_FILE)

    @property
    def vendor_dir(self) -> Path:
        return self.artifact(VENDOR_DIR)


def validate_config(config: Any) -> None:
    if not isinstance(config, dict):
        raise ConfigError("rag-chat.config.json must be an object")
    locales = config.get("locales")
    if not isinstance(locales, dict):
        raise ConfigError("rag-chat.config.json needs a 'locales' object")
    supported = locales.get("supported")
    if not isinstance(supported, list) or not supported:
        raise ConfigError("locales.supported must be a non-empty list")
    if locales.get("default") not in supported:
        raise ConfigError("locales.default must be listed in locales.supported")
    trainer = config.get("trainer")
    if trainer is not None and not isinstance(trainer, dict):
        raise ConfigError("'trainer' must be an object")
    backend = (trainer or {}).get("exportBackend")
    if backend is not None and backend not in EXPORT_BACKENDS:
        raise ConfigError(
            f"trainer.exportBackend must be one of {', '.join(EXPORT_BACKENDS)}, got {backend!r}"
        )
    raw_gate = (trainer or {}).get("gate")
    if raw_gate is not None and not isinstance(raw_gate, dict):
        raise ConfigError("trainer.gate must be an object")
    gate = raw_gate or {}
    ratio = gate.get("minUsefulRatio")
    if ratio is not None and (isinstance(ratio, bool) or not (isinstance(ratio, (int, float)) and 0 <= ratio <= 1)):
        raise ConfigError("trainer.gate.minUsefulRatio must be between 0 and 1")
    minimum = gate.get("minUseful")
    if minimum is not None and (isinstance(minimum, bool) or not (isinstance(minimum, int) and minimum >= 0)):
        raise ConfigError("trainer.gate.minUseful must be a non-negative integer")
    grounding = gate.get("minCitationGroundingRate")
    if grounding is not None and (
        isinstance(grounding, bool) or not (isinstance(grounding, (int, float)) and 0 <= grounding <= 1)
    ):
        raise ConfigError("trainer.gate.minCitationGroundingRate must be between 0 and 1")
    if trainer and "foldSystemIntoUser" in trainer:
        parse_strict_bool(trainer.get("foldSystemIntoUser"), "trainer.foldSystemIntoUser")
    browser = config.get("browser")
    if isinstance(browser, dict):
        if "foldSystemIntoUser" in browser:
            parse_strict_bool(browser.get("foldSystemIntoUser"), "browser.foldSystemIntoUser")
        generation = browser.get("generation")
        if isinstance(generation, dict) and "enableThinking" in generation:
            parse_strict_bool(generation.get("enableThinking"), "browser.generation.enableThinking")
        if isinstance(generation, dict) and "foldSystemIntoUser" in generation:
            parse_strict_bool(generation.get("foldSystemIntoUser"), "browser.generation.foldSystemIntoUser")
    eval_generation = (trainer or {}).get("evalGeneration") if isinstance(trainer, dict) else None
    if isinstance(eval_generation, dict) and "enableThinking" in eval_generation:
        parse_strict_bool(eval_generation.get("enableThinking"), "trainer.evalGeneration.enableThinking")
