"""Deterministic grounded-QA rubric.

Invented means a markdown href or a bare URL is not a chunk href and does not
appear in the chunk text. The refusal phrase and key-fact overlap decide the
other labels. There is no judge model in the score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from local_rag_ft.config import DEFAULT_REFUSAL, DEFAULT_SENTINELS
from local_rag_ft.textutil import BARE_URL, LINK, normalize

Expect = Literal["answer", "refusal", "greeting"]
Label = Literal["faithful", "partial", "invented", "refusal-correct", "refusal-wrong"]

DEFAULT_GREETING_TOKENS = frozenset({"hello", "hi", "hey", "hola", "buenas"})


@dataclass(frozen=True)
class Rubric:
    """Texts the rubric treats as refusals and greetings."""

    refusal_texts: tuple[str, ...] = (DEFAULT_REFUSAL,)
    no_evidence: str = DEFAULT_SENTINELS["noEvidence"]
    greeting_sentinel: str = DEFAULT_SENTINELS["greeting"]
    greeting_tokens: frozenset[str] = field(default_factory=lambda: DEFAULT_GREETING_TOKENS)
    allowed_paths: tuple[str, ...] = ()

    @classmethod
    def from_project(cls, project: Any) -> Rubric:
        sentinels = project.sentinels
        words = {normalize(word) for word in project.greeting_words()}
        return cls(
            refusal_texts=tuple(project.refusal_texts()),
            no_evidence=sentinels["noEvidence"],
            greeting_sentinel=sentinels["greeting"],
            greeting_tokens=frozenset(DEFAULT_GREETING_TOKENS | words),
            allowed_paths=tuple((project.config.get("links") or {}).get("allowedPaths") or ()),
        )


@dataclass(frozen=True)
class Score:
    label: Label
    matched_facts: int
    fact_count: int


def _link_sub(answer: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def keep(match: Any) -> str:
        found.append(str(match.group(2)))
        return " "

    without = LINK.sub(keep, answer)
    for url in BARE_URL.findall(without):
        found.append(url.rstrip(".,;:!?"))
    return without, found


def _trim(href: str) -> str:
    return href[:-1] if len(href) > 1 and href.endswith("/") else href


def _allowed(norm: str, allowed_paths: tuple[str, ...]) -> bool:
    for entry in allowed_paths:
        if entry.endswith("*"):
            prefix = entry[:-1]
            if prefix and norm.startswith(prefix):
                return True
        elif _trim(entry) == norm:
            return True
    return False


def _grounded(href: str, chunks: list[dict[str, Any]], allowed_paths: tuple[str, ...] = ()) -> bool:
    raw = href.strip()
    norm = _trim(raw)
    if _allowed(norm, allowed_paths):
        return True
    for chunk in chunks:
        if norm == _trim(str(chunk.get("href") or "")):
            return True
        blob = "\n".join(
            [
                str(chunk.get("text") or ""),
                str(chunk.get("citation") or ""),
                str(chunk.get("title") or ""),
                str(chunk.get("heading") or ""),
            ]
        )
        if raw and (raw in blob or norm in blob):
            return True
    return False


def has_invented_url(
    answer: str,
    chunks: list[dict[str, Any]],
    allowed_paths: tuple[str, ...] = (),
) -> bool:
    _, found = _link_sub(answer)
    return any(href and not _grounded(href, chunks, allowed_paths) for href in found)


def is_refusal(answer: str, rubric: Rubric | None = None) -> bool:
    rubric = rubric or Rubric()
    if answer.strip() == rubric.no_evidence:
        return True
    return any(text and text in answer for text in rubric.refusal_texts)


def is_greeting_answer(answer: str, rubric: Rubric | None = None) -> bool:
    rubric = rubric or Rubric()
    stripped = answer.strip()
    if stripped == rubric.greeting_sentinel:
        return True
    if len(stripped) > 180 or is_refusal(stripped, rubric):
        return False
    return bool(set(normalize(stripped).split()) & set(rubric.greeting_tokens))


def fact_overlap(answer: str, key_facts: list[str]) -> tuple[int, int]:
    haystack = normalize(answer)
    usable = [fact for fact in key_facts if normalize(fact)]
    matched = sum(1 for fact in usable if normalize(fact) in haystack)
    return matched, len(usable)


def score_answer(
    *,
    expect: Expect,
    answer: str,
    chunks: list[dict[str, Any]],
    key_facts: list[str],
    rubric: Rubric | None = None,
) -> Score:
    rubric = rubric or Rubric()
    if has_invented_url(answer, chunks, rubric.allowed_paths):
        matched, total = fact_overlap(answer, key_facts)
        return Score("invented", matched, total)

    if is_refusal(answer, rubric):
        label: Label = "refusal-correct" if expect == "refusal" else "refusal-wrong"
        return Score(label, 0, len(key_facts))

    if expect == "refusal":
        return Score("refusal-wrong", 0, len(key_facts))

    if expect == "greeting":
        label = "faithful" if is_greeting_answer(answer, rubric) else "partial"
        return Score(label, 0, 0)

    matched, total = fact_overlap(answer, key_facts)
    label = "faithful" if matched == total else "partial"
    return Score(label, matched, total)
