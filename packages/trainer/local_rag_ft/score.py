"""Deterministic grounded-QA rubric.

Invented means a markdown href or a bare URL is not a chunk href and does not
appear in the chunk text. The refusal phrase and key-fact overlap decide the
other labels. There is no judge model in the score.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from local_rag_ft.config import DEFAULT_REFUSAL, DEFAULT_SENTINELS
from local_rag_ft.textutil import (
    BARE_URL,
    normalize,
    replace_markdown_links,
    strip_code_segments,
)

Expect = Literal["answer", "refusal", "greeting"]
Label = Literal["faithful", "partial", "invented", "refusal-correct", "refusal-wrong"]
Faithfulness = Literal["faithful", "unsupported", "non_answer"]
SliceKind = Literal["answered", "refused"]

DEFAULT_GREETING_TOKENS = frozenset({"hello", "hi", "hey", "hola", "buenas"})


@dataclass(frozen=True)
class Rubric:
    """Texts the rubric treats as refusals and greetings."""

    refusal_texts: tuple[str, ...] = (DEFAULT_REFUSAL,)
    no_evidence: str = DEFAULT_SENTINELS["noEvidence"]
    greeting_sentinel: str = DEFAULT_SENTINELS["greeting"]
    greeting_tokens: frozenset[str] = field(default_factory=lambda: DEFAULT_GREETING_TOKENS)
    allowed_paths: tuple[str, ...] = ()
    validate_passage_citations: bool = False

    @classmethod
    def from_project(cls, project: Any) -> Rubric:
        sentinels = project.sentinels
        words = {normalize(word) for word in project.greeting_words()}
        citation_style = str((project.config.get("prompt") or {}).get("citationStyle") or "markdown")
        return cls(
            refusal_texts=tuple(project.refusal_texts()),
            no_evidence=sentinels["noEvidence"],
            greeting_sentinel=sentinels["greeting"],
            greeting_tokens=frozenset(DEFAULT_GREETING_TOKENS | words),
            allowed_paths=tuple((project.config.get("links") or {}).get("allowedPaths") or ()),
            validate_passage_citations=citation_style in {"passage", "both"},
        )


@dataclass(frozen=True)
class Score:
    label: Label
    matched_facts: int
    fact_count: int


_BARE_BRACKET_RE = re.compile(r"\[(/[^\]\s]+)\]")
_BLOCKED_SCHEME_RE = re.compile(r"^(?:javascript|data|vbscript):", re.IGNORECASE)
_HTTP_SCHEME_RE = re.compile(r"^https?://", re.IGNORECASE)
_BOUNDARY_CHAR_RE = re.compile(r"[A-Za-z0-9/_#?=&.-]")


def _compact_href(href: str) -> str:
    return "".join(ch for ch in href if ord(ch) > 31 and ord(ch) != 127 and not ch.isspace())


def _is_navigable_href(href: str) -> bool:
    compact = _compact_href(href)
    if not compact or _BLOCKED_SCHEME_RE.match(compact):
        return False
    if compact.startswith("/") and not compact.startswith("//"):
        return True
    return bool(_HTTP_SCHEME_RE.match(compact))


def _bounded_includes(blob: str, needle: str) -> bool:
    if not needle:
        return False
    start = 0
    while start < len(blob):
        at = blob.find(needle, start)
        if at < 0:
            return False
        after = at + len(needle)
        if after >= len(blob) or not _BOUNDARY_CHAR_RE.match(blob[after]):
            return True
        start = at + 1
    return False


def _link_sub(answer: str) -> tuple[str, list[str]]:
    found: list[str] = []
    plain = strip_code_segments(answer, " ")

    def keep(_label: str, href: str) -> str:
        found.append(href)
        return " "

    without = replace_markdown_links(plain, keep)
    for path in _BARE_BRACKET_RE.findall(without):
        found.append(path)
    without = _BARE_BRACKET_RE.sub(" ", without)
    for url in BARE_URL.findall(without):
        found.append(url.rstrip(".,;:!?"))
    return without, found


def _trim(href: str) -> str:
    cleaned = href.strip().rstrip(".,;:!?")
    return cleaned[:-1] if len(cleaned) > 1 and cleaned.endswith("/") else cleaned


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
    if not _is_navigable_href(norm):
        return False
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
        if raw and (_bounded_includes(blob, raw) or _bounded_includes(blob, norm)):
            return True
    return False


_PASSAGE_CITE_RE = re.compile(r"\[(\d+)\](?!\()")
def _strip_code(text: str, repl: str = "") -> str:
    return strip_code_segments(text, repl)


def extract_passage_citations(answer: str) -> list[int]:
    """Return unique 1-based numeric passage citations like [1], [2] in order."""
    without_code = _strip_code(answer)
    seen: set[int] = set()
    cited: list[int] = []
    for match in _PASSAGE_CITE_RE.finditer(without_code):
        value = int(match.group(1))
        if value not in seen:
            seen.add(value)
            cited.append(value)
    return cited


def has_invalid_passage_citation(answer: str, chunks: list[dict[str, Any]]) -> bool:
    """True when an answer cites a numeric passage ID outside 1..len(chunks)."""
    limit = len(chunks)
    return any(cid < 1 or cid > limit for cid in extract_passage_citations(answer))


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


def _contains_fact(haystack: str, needle: str) -> bool:
    prefix = r"(?<!\w)" if needle[0].isalnum() else ""
    suffix = r"(?!\w)" if needle[-1].isalnum() else ""
    return re.search(prefix + re.escape(needle) + suffix, haystack) is not None


def fact_overlap(answer: str, key_facts: list[str]) -> tuple[int, int]:
    haystack = normalize(answer)
    usable = [normalize(fact) for fact in key_facts if normalize(fact)]
    matched = sum(1 for fact in usable if _contains_fact(haystack, fact))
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
    if has_invented_url(answer, chunks, rubric.allowed_paths) or (
        rubric.validate_passage_citations and has_invalid_passage_citation(answer, chunks)
    ):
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
    if rubric.validate_passage_citations:
        grounding = check_citation_grounding(answer, chunks)
        ungrounded = grounding["ungroundedCitations"]
        if any(item["reason"] in {"out-of-range", "number-mismatch"} for item in ungrounded):
            return Score("invented", matched, total)
        if grounding["ungroundedSentences"] > 0:
            return Score("partial", matched, total)
    label = "faithful" if matched == total else "partial"
    return Score(label, matched, total)


def slice_kind(expect: Expect | str) -> SliceKind:
    """Group evaluation questions into answerable ('answered') vs abstention ('refused') slices."""
    return "refused" if expect == "refusal" else "answered"


def classify_faithfulness(expect: Expect | str, label: Label | str) -> Faithfulness:
    """Map a deterministic rubric label into faithful / unsupported / non_answer."""
    if expect == "refusal":
        return "faithful" if label == "refusal-correct" else "unsupported"
    if label == "faithful":
        return "faithful"
    if label == "refusal-wrong":
        return "non_answer"
    return "unsupported"


def _empty_slice() -> dict[str, int]:
    return {"total": 0, "faithful": 0, "unsupported": 0, "non_answer": 0}


def faithfulness_breakdown(
    items: list[dict[str, Any]],
    *,
    verdict_key: str = "faithfulness",
) -> dict[str, dict[str, int]]:
    """Aggregate faithful / unsupported / non_answer counts split by answered vs refused slices."""
    answered = _empty_slice()
    refused = _empty_slice()
    overall = _empty_slice()
    for item in items:
        expect = str(item.get("expect") or "answer")
        kind = slice_kind(expect)
        verdict = item.get(verdict_key)
        if verdict not in {"faithful", "unsupported", "non_answer"}:
            verdict = classify_faithfulness(expect, str(item.get("label") or "partial"))
        bucket = refused if kind == "refused" else answered
        bucket["total"] += 1
        bucket[verdict] += 1
        overall["total"] += 1
        overall[verdict] += 1
    return {"answered": answered, "refused": refused, "overall": overall}

_GROUNDING_STOPWORDS = frozenset({
    "the", "and", "for", "with", "your", "you", "what", "how", "where", "when", "which", "who",
    "whom", "whose", "why", "does", "did", "have", "has", "about", "from", "that", "this", "are",
    "was", "do", "or", "if", "at", "on", "in", "of", "to", "is", "it", "be", "as", "an", "my",
    "we", "he", "so",
    "que", "cual", "cuales", "como", "donde", "cuando", "el", "la", "los", "las", "lo", "un",
    "una", "unos", "unas", "de", "del", "al", "en", "es", "son", "por", "con", "para", "sobre",
    "me", "te", "se", "mi", "mis", "tu", "tus", "su", "sus", "tenes", "tienes", "tengo", "tiene",
    "tienen", "hace", "hiciste", "hizo", "era", "ya", "yo", "si", "ni", "no", "ok", "va", "ve",
    "oy", "eh",
    "but", "not", "can", "will", "would", "could", "should", "into", "onto", "over", "under",
    "also", "just", "very", "more", "most", "some", "such", "than", "then", "them", "they",
    "their", "there", "these", "those", "been", "being", "were",
    "pero", "mas", "muy", "sin", "esto", "eso", "esta", "este", "ese", "esa",
})
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
GROUNDING_NUM_RE = re.compile(r"\b\d[\d.,]*\b")
GROUNDING_SPLIT_RE = re.compile(r"[\W_]+", re.UNICODE)


def _grounding_tokens(text: str) -> set[str]:
    cleaned = _strip_code(text, " ")
    cleaned = replace_markdown_links(cleaned, lambda label, _href: label)
    cleaned = _PASSAGE_CITE_RE.sub(" ", cleaned)
    norm = normalize(cleaned)
    return {
        token
        for token in GROUNDING_SPLIT_RE.split(norm)
        if len(token) >= 3 and not token.isdigit() and token not in _GROUNDING_STOPWORDS
    }


def _grounding_numbers(text: str) -> set[str]:
    cleaned = _strip_code(text, " ")
    cleaned = replace_markdown_links(cleaned, lambda label, _href: label)
    cleaned = _PASSAGE_CITE_RE.sub(" ", cleaned)
    return set(GROUNDING_NUM_RE.findall(cleaned))


def _is_citation_only_segment(segment: str) -> bool:
    if not extract_passage_citations(segment):
        return False
    remainder = _PASSAGE_CITE_RE.sub("", segment)
    return not any(ch.isalnum() for ch in remainder)


def _split_sentences_for_grounding(text: str) -> list[str]:
    raw = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    sentences: list[str] = []
    for seg in raw:
        if sentences and _is_citation_only_segment(seg):
            sentences[-1] = f"{sentences[-1]} {seg}"
        else:
            sentences.append(seg)
    return sentences


def check_citation_grounding(
    answer: str,
    chunks: list[dict[str, Any]],
    *,
    min_overlap: float = 0.2,
) -> dict[str, Any]:
    """Deterministic sentence-level citation grounding check."""
    without_code = _strip_code(answer)
    sentences = _split_sentences_for_grounding(without_code)
    chunk_features = []
    for chunk in chunks:
        blob = " ".join(
            [
                str(chunk.get("title") or ""),
                str(chunk.get("heading") or ""),
                str(chunk.get("text") or ""),
            ]
        )
        chunk_features.append((_grounding_tokens(blob), _grounding_numbers(blob)))

    cited_sentences = 0
    grounded_sentences = 0
    ungrounded_sentences = 0
    ungrounded_citations: list[dict[str, Any]] = []

    for sentence in sentences:
        ids = extract_passage_citations(sentence)
        if not ids:
            continue
        cited_sentences += 1
        sent_tokens = _grounding_tokens(sentence)
        sent_numbers = _grounding_numbers(sentence)
        cited_numbers_union: set[str] = set()
        for cid in ids:
            if 1 <= cid <= len(chunk_features):
                cited_numbers_union.update(chunk_features[cid - 1][1])
        sentence_ok = True

        for cid in ids:
            if cid < 1 or cid > len(chunk_features):
                sentence_ok = False
                ungrounded_citations.append(
                    {
                        "sentence": sentence,
                        "passageId": cid,
                        "overlap": 0.0,
                        "reason": "out-of-range",
                    }
                )
                continue
            chunk_tokens, _chunk_numbers = chunk_features[cid - 1]
            matched = len(sent_tokens & chunk_tokens)
            overlap = (matched / len(sent_tokens)) if sent_tokens else 1.0
            number_mismatch = bool(sent_numbers - cited_numbers_union)
            if number_mismatch:
                sentence_ok = False
                ungrounded_citations.append(
                    {
                        "sentence": sentence,
                        "passageId": cid,
                        "overlap": round(overlap, 4),
                        "reason": "number-mismatch",
                    }
                )
            elif sent_tokens and (matched == 0 or overlap < min_overlap):
                sentence_ok = False
                ungrounded_citations.append(
                    {
                        "sentence": sentence,
                        "passageId": cid,
                        "overlap": round(overlap, 4),
                        "reason": "low-overlap",
                    }
                )

        if sentence_ok:
            grounded_sentences += 1
        else:
            ungrounded_sentences += 1

    rate = (grounded_sentences / cited_sentences) if cited_sentences else 1.0
    return {
        "citedSentences": cited_sentences,
        "groundedSentences": grounded_sentences,
        "ungroundedSentences": ungrounded_sentences,
        "ungroundedCitations": ungrounded_citations,
        "groundingRate": round(rate, 4),
    }


def slice_faithfulness_breakdown(
    items: list[dict[str, Any]],
    *,
    slice_key: str = "questionSlice",
    verdict_key: str = "faithfulness",
) -> dict[str, dict[str, int]]:
    """Aggregate faithful / unsupported / non_answer counts per optional question slice."""
    buckets: dict[str, dict[str, int]] = {}
    for item in items:
        raw_slice = item.get(slice_key)
        name = str(raw_slice).strip() if isinstance(raw_slice, str) and raw_slice.strip() else "untagged"
        bucket = buckets.setdefault(name, _empty_slice())
        expect = str(item.get("expect") or "answer")
        verdict = item.get(verdict_key)
        if verdict not in {"faithful", "unsupported", "non_answer"}:
            verdict = classify_faithfulness(expect, str(item.get("label") or "partial"))
        bucket["total"] += 1
        bucket[verdict] += 1
    return buckets
