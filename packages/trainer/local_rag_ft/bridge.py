"""Call the TypeScript retrieval and prompt builder. Python never reimplements them.

The bridge is the ``local-rag-bridge`` Node CLI from ``@local-rag-chat/runtime``.
Requests and responses are JSON over stdin/stdout.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

BRIDGE_ENV = "LOCAL_RAG_BRIDGE"
WORKSPACE_CLI = Path(__file__).resolve().parents[2] / "runtime" / "dist" / "cli" / "bridge.js"


class BridgeError(RuntimeError):
    """The bridge CLI is missing or reported an error."""


def resolve_bridge_command(
    config: dict[str, Any] | None = None,
    env: dict[str, str] | None = None,
    *,
    workspace_cli: Path = WORKSPACE_CLI,
) -> list[str]:
    """Pick the command that launches the bridge.

    Order: ``LOCAL_RAG_BRIDGE`` env var, ``trainer.bridge.command`` in the
    config, the runtime package built inside this workspace, then
    ``local-rag-bridge`` on PATH.
    """
    environment = os.environ if env is None else env
    from_env = environment.get(BRIDGE_ENV, "").strip()
    if from_env:
        return shlex.split(from_env)

    configured = ((config or {}).get("trainer") or {}).get("bridge", {}).get("command")
    if isinstance(configured, str) and configured.strip():
        return shlex.split(configured)
    if isinstance(configured, list) and configured and all(isinstance(part, str) for part in configured):
        return list(configured)

    if workspace_cli.is_file():
        return ["node", str(workspace_cli)]
    on_path = shutil.which("local-rag-bridge")
    if on_path:
        return [on_path]
    raise BridgeError(
        "local-rag-bridge was not found. Build it with `npm run build` in packages/runtime, "
        f"put it on PATH, or set {BRIDGE_ENV} / trainer.bridge.command."
    )


class Bridge:
    def __init__(
        self,
        command: list[str],
        config_path: Path,
        corpus_path: Path | None = None,
        embeddings_path: Path | None = None,
    ) -> None:
        self.command = command
        self.config_path = Path(config_path)
        self.corpus_path = Path(corpus_path) if corpus_path else None
        self.embeddings_path = Path(embeddings_path) if embeddings_path else None

    @classmethod
    def from_project(cls, project: Any) -> Bridge:
        hybrid = (project.config.get("retriever") or {}).get("hybrid") or {}
        emb_rel = hybrid.get("embeddingsPath") if hybrid.get("enabled", True) else None
        emb_path = (
            (project.config_path.parent / emb_rel).resolve()
            if isinstance(emb_rel, str) and emb_rel
            else None
        )
        return cls(
            resolve_bridge_command(project.config),
            project.config_path,
            project.corpus_path,
            embeddings_path=emb_path,
        )

    def _call(self, sub: str, payload: dict[str, Any], extra: list[str]) -> dict[str, Any]:
        argv = [*self.command, sub, "--config", str(self.config_path), *extra]
        try:
            completed = subprocess.run(
                argv,
                input=json.dumps(payload, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
        except FileNotFoundError as exc:
            raise BridgeError(f"cannot launch the bridge ({argv[0]}): {exc}") from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip()
            try:
                detail = str(json.loads(detail).get("error", detail))
            except (json.JSONDecodeError, AttributeError):
                pass
            raise BridgeError(f"bridge {sub} failed: {detail or 'exit ' + str(completed.returncode)}")
        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise BridgeError(f"bridge {sub} returned invalid JSON") from exc
        if not isinstance(result, dict) or not isinstance(result.get("items"), list):
            raise BridgeError(f"bridge {sub} returned no items")
        return result

    def render(self, requests: list[dict[str, Any]]) -> dict[str, tuple[str, str]]:
        """System prompt and wrapped question for each request, keyed by id."""
        result = self._call("render", {"items": requests}, [])
        return {str(item["id"]): (str(item["system"]), str(item["question"])) for item in result["items"]}

    def prepare(self, requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Run production retrieval and gates for each request."""
        if self.corpus_path is None:
            raise BridgeError("prepare needs a corpus path")
        extra = ["--corpus", str(self.corpus_path)]
        if self.embeddings_path is not None:
            extra.extend(["--embeddings", str(self.embeddings_path)])
        result = self._call("prepare", {"items": requests}, extra)
        return result["items"]
