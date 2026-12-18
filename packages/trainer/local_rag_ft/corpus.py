"""Load the consumer's corpus."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from local_rag_ft.config import ConfigError, read_json

REQUIRED_FIELDS = ("id", "locale", "kind", "slug", "title", "text", "href", "citation")


def load_corpus(path: Path) -> list[dict[str, Any]]:
    """Accept ``{"chunks": [...]}`` or a bare list and validate the chunk shape."""
    payload = read_json(path, "corpus")
    chunks = payload.get("chunks") if isinstance(payload, dict) else payload
    if not isinstance(chunks, list) or not chunks:
        raise ConfigError(f"{path} has no chunks")
    seen: set[str] = set()
    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ConfigError(f"{path}: chunk {index} must be an object")
        for name in REQUIRED_FIELDS:
            if not isinstance(chunk.get(name), str):
                raise ConfigError(f"{path}: chunk {index} needs a string {name!r}")
        heading = chunk.get("heading")
        if heading is not None and not isinstance(heading, str):
            raise ConfigError(f"{path}: chunk {index} heading must be a string or null")
        if chunk["id"] in seen:
            raise ConfigError(f"{path}: duplicate chunk id {chunk['id']!r}")
        seen.add(chunk["id"])
    return chunks


def write_corpus(path: Path, chunks: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"version": 1, "chunks": chunks}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
