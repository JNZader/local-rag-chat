"""Evaluation questions: the consumer's fixed set plus questions about changed chunks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from local_rag_ft.config import ConfigError, Project, read_json
from local_rag_ft.textutil import chunk_digest, normalize

EXPECTATIONS = ("answer", "refusal", "greeting")
WORD = re.compile(r"[^\W\d_]{6,}")
NUMBER = re.compile(r"\d[\d.,]*")
AUTO_CAP = 24

DEFAULT_AUTO_QUERY = {
    "en": "What do the published sources say about {title}?",
    "es": "¿Qué dicen las fuentes publicadas sobre {title}?",
}


def load_eval_questions(path: Path) -> list[dict[str, Any]]:
    """Read ``{"questions": [...]}`` or a bare list. Any number of questions is valid."""
    payload = read_json(path, "eval questions")
    questions = payload.get("questions") if isinstance(payload, dict) else payload
    if not isinstance(questions, list) or not questions:
        raise ConfigError(f"{path} must contain at least one question")
    seen: set[str] = set()
    result: list[dict[str, Any]] = []
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise ConfigError(f"{path}: question {index} must be an object")
        for name in ("id", "locale", "query"):
            if not isinstance(item.get(name), str) or not item[name].strip():
                raise ConfigError(f"{path}: question {index} needs a non-empty {name!r}")
        if item.get("expect") not in EXPECTATIONS:
            raise ConfigError(
                f"{path}: question {item['id']!r} expect must be one of {', '.join(EXPECTATIONS)}"
            )
        facts = item.get("keyFacts", [])
        if not isinstance(facts, list) or any(not isinstance(fact, str) for fact in facts):
            raise ConfigError(f"{path}: question {item['id']!r} keyFacts must be a list of strings")
        if item["expect"] == "answer" and not facts:
            raise ConfigError(f"{path}: question {item['id']!r} expects an answer and needs keyFacts")
        relevant_raw = item.get("relevantChunkIds", item.get("relevant_chunk_ids"))
        relevant_ids: list[str] | None = None
        if relevant_raw is not None:
            if not isinstance(relevant_raw, list) or any(
                not isinstance(cid, str) or not cid.strip() for cid in relevant_raw
            ):
                raise ConfigError(
                    f"{path}: question {item['id']!r} relevantChunkIds must be a list of non-empty strings"
                )
            relevant_ids = [cid.strip() for cid in relevant_raw]

        eval_slice = item.get("slice")
        if eval_slice is not None:
            if not isinstance(eval_slice, str) or not eval_slice.strip():
                raise ConfigError(f"{path}: question {item['id']!r} slice must be a non-empty string")
            eval_slice = eval_slice.strip()

        prior_raw = item.get("priorQuery", item.get("prior_query"))
        prior_query: str | None = None
        if prior_raw is not None:
            if not isinstance(prior_raw, str):
                raise ConfigError(f"{path}: question {item['id']!r} priorQuery must be a string")
            prior_query = prior_raw.strip() or None

        if item["id"] in seen:
            raise ConfigError(f"{path}: duplicate question id {item['id']!r}")
        seen.add(item["id"])
        normalized_item: dict[str, Any] = {
            **item,
            "path": item.get("path") or "/",
            "keyFacts": list(facts),
            "priorQuery": prior_query,
        }
        if relevant_ids is not None:
            normalized_item["relevantChunkIds"] = relevant_ids
        if eval_slice is not None:
            normalized_item["slice"] = eval_slice
        result.append(normalized_item)
    return result


def held_out_queries(questions: list[dict[str, Any]]) -> set[str]:
    return {normalize(str(item["query"])) for item in questions}


def changed_chunks(
    previous: list[dict[str, Any]] | None,
    current: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not previous:
        return []
    old = {str(chunk["id"]): chunk_digest(chunk) for chunk in previous}
    return [chunk for chunk in current if old.get(str(chunk["id"])) != chunk_digest(chunk)]


def key_facts_for(chunk: dict[str, Any]) -> list[str]:
    facts: list[str] = []
    for number in NUMBER.findall(str(chunk.get("text") or "")):
        if number not in facts:
            facts.append(number)
        if len(facts) == 3:
            return facts
    if facts:
        return facts
    words = WORD.findall(str(chunk.get("text") or ""))
    if words:
        return words[:2]
    title = str(chunk.get("title") or "").strip()
    return [title] if title else ["source"]


def auto_questions(
    chunks: list[dict[str, Any]],
    project: Project | None = None,
    *,
    cap: int | None = None,
) -> list[dict[str, Any]]:
    """Questions about chunks whose content changed since the previous revision."""
    settings = (project.trainer.get("eval") or {}) if project else {}
    queries = {**DEFAULT_AUTO_QUERY, **(settings.get("autoQuery") or {})}
    paths = settings.get("autoPath") or {}
    limit = cap if cap is not None else int(settings.get("autoCap", AUTO_CAP))
    fallback_locale = project.default_locale if project else "en"
    ordered = sorted(chunks, key=lambda chunk: str(chunk["id"]))[:limit]
    questions: list[dict[str, Any]] = []
    for chunk in ordered:
        locale = str(chunk["locale"])
        template = queries.get(locale) or queries.get(fallback_locale) or DEFAULT_AUTO_QUERY["en"]
        path_template = paths.get(locale) or paths.get(fallback_locale) or "/"
        questions.append(
            {
                "id": f"auto:{chunk['id']}",
                "locale": locale,
                "path": path_template.format(slug=chunk["slug"], href=chunk["href"]),
                "expect": "answer",
                "query": template.format(title=chunk["title"]),
                "keyFacts": key_facts_for(chunk),
                "relevantChunkIds": [str(chunk["id"])],
                "priorQuery": None,
                "slice": "auto",
                "group": "auto",
            }
        )
    return questions
