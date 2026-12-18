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
RETRIEVER_ENV = "LOCAL_RAG_RETRIEVER"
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


def resolve_retriever_module(
    project: Any,
    override: str | Path | None = None,
    env: dict[str, str] | None = None,
) -> Path | None:
    """Pick the custom retriever module passed to the bridge as ``--retriever``.

    Order: explicit ``override`` (the ``--retriever`` CLI flag), the
    ``LOCAL_RAG_RETRIEVER`` env var, then ``trainer.bridge.retriever`` in the
    config. Relative paths resolve against the config file directory.
    """
    environment = os.environ if env is None else env
    candidate: str | Path | None = override
    if candidate is None or str(candidate).strip() == "":
        candidate = environment.get(RETRIEVER_ENV, "").strip() or None
    if candidate is None:
        bridge_section = (project.config.get("trainer") or {}).get("bridge") or {}
        configured = bridge_section.get("retriever") if isinstance(bridge_section, dict) else None
        if configured is not None and not isinstance(configured, str):
            raise BridgeError("trainer.bridge.retriever must be a path string")
        candidate = configured.strip() if isinstance(configured, str) and configured.strip() else None
    if candidate is None:
        return None
    path = Path(candidate)
    if not path.is_absolute():
        path = Path(project.config_path).resolve().parent / path
    return path.resolve()


class Bridge:
    def __init__(
        self,
        command: list[str],
        config_path: Path,
        corpus_path: Path | None = None,
        embeddings_path: Path | None = None,
        retriever_path: Path | None = None,
    ) -> None:
        self.command = command
        self.config_path = Path(config_path)
        self.corpus_path = Path(corpus_path) if corpus_path else None
        self.embeddings_path = Path(embeddings_path) if embeddings_path else None
        self.retriever_path = Path(retriever_path) if retriever_path else None

    @classmethod
    def from_project(cls, project: Any, retriever_path: str | Path | None = None) -> Bridge:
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
            retriever_path=resolve_retriever_module(project, retriever_path),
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

    def _prepare_extra(self) -> list[str]:
        if self.corpus_path is None:
            raise BridgeError("prepare needs a corpus path")
        extra = ["--corpus", str(self.corpus_path)]
        if self.embeddings_path is not None:
            extra.extend(["--embeddings", str(self.embeddings_path)])
        if self.retriever_path is not None:
            extra.extend(["--retriever", str(self.retriever_path)])
        return extra

    def prepare(
        self,
        requests: list[dict[str, Any]],
        *,
        retriever_overrides: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run production retrieval and gates for each request."""
        payload: dict[str, Any] = {"items": requests}
        if retriever_overrides:
            payload["retrieverOverrides"] = retriever_overrides
        result = self._call("prepare", payload, self._prepare_extra())
        return result["items"]

    def prepare_runs(
        self,
        requests: list[dict[str, Any]],
        runs: list[dict[str, Any]],
    ) -> dict[str, list[dict[str, Any]]]:
        """Run multiple retriever override configurations in a single bridge process."""
        extra = self._prepare_extra()
        argv = [*self.command, "prepare", "--config", str(self.config_path), *extra]
        payload = {"items": requests, "runs": runs}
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
            raise BridgeError(f"bridge prepare runs failed: {detail or 'exit ' + str(completed.returncode)}")
        try:
            result = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            raise BridgeError("bridge prepare runs returned invalid JSON") from exc
        if not isinstance(result, dict) or not isinstance(result.get("runs"), list):
            raise BridgeError("bridge prepare runs returned no runs")
        return {str(run["id"]): list(run["items"]) for run in result["runs"]}

