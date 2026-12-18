from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from local_rag_ft.config import Project

FIXTURES = Path(__file__).parent / "fixtures"
RUNTIME = Path(__file__).resolve().parents[2] / "runtime"
BRIDGE_JS = RUNTIME / "dist" / "cli" / "bridge.js"


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A throwaway consumer directory holding copies of the fixture files."""
    for name in ("rag-chat.config.json", "corpus.json", "eval-questions.json", "small-model.json"):
        shutil.copy(FIXTURES / name, tmp_path / name)
    return tmp_path


@pytest.fixture
def project(workspace: Path) -> Project:
    return Project.load(
        config_path=workspace / "rag-chat.config.json",
        manifest_path=workspace / "small-model.json",
        corpus_path=workspace / "corpus.json",
        eval_questions_path=workspace / "eval-questions.json",
        workdir=workspace / "artifacts",
    )


@pytest.fixture(scope="session")
def built_bridge() -> Path:
    """Path to the compiled local-rag-bridge, building it when possible.

    Set LOCAL_RAG_REQUIRE_BRIDGE=1 (CI does) to fail instead of skip when it
    cannot be built.
    """
    required = os.environ.get("LOCAL_RAG_REQUIRE_BRIDGE") == "1"
    if not BRIDGE_JS.is_file():
        npm = shutil.which("npm")
        if npm and shutil.which("node") and (RUNTIME / "node_modules").is_dir():
            subprocess.run([npm, "run", "build"], cwd=RUNTIME, check=True, capture_output=True)
    if not BRIDGE_JS.is_file():
        message = "packages/runtime/dist/cli/bridge.js is missing: run `npm ci && npm run build` in packages/runtime"
        if required:
            pytest.fail(message)
        pytest.skip(message)
    return BRIDGE_JS


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
