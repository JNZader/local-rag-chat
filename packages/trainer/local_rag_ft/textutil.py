"""Text helpers shared by the dataset builder and the scorer."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any

LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
BARE_URL = re.compile(r"https?://[^\s<>\)\]]+")
SENTENCE = re.compile(r"(?<=[.!?])\s+")
THINKING = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


def split_code_segments(text: str) -> list[tuple[str, bool]]:
    """Split markdown into (segment, is_code) tuples.

    Handles CommonMark fenced blocks (3+ backticks or tildes, closing fence of
    at least the same length or EOF) and inline code spans of any backtick run
    length.
    """
    segments: list[tuple[str, bool]] = []
    length = len(text)
    plain_start = 0
    i = 0

    def flush_plain(end: int) -> None:
        if end > plain_start:
            segments.append((text[plain_start:end], False))

    while i < length:
        if i == 0 or text[i - 1] == "\n":
            indent = 0
            while indent < 3 and i + indent < length and text[i + indent] == " ":
                indent += 1
            fence_start = i + indent
            ch = text[fence_start] if fence_start < length else ""
            if ch in ("`", "~"):
                fence_len = 0
                while fence_start + fence_len < length and text[fence_start + fence_len] == ch:
                    fence_len += 1
                if fence_len >= 3:
                    line_end = text.find("\n", fence_start + fence_len)
                    if line_end == -1:
                        line_end = length
                    info = text[fence_start + fence_len : line_end]
                    if ch == "~" or "`" not in info:
                        flush_plain(i)
                        pos = line_end + 1 if line_end < length else length
                        block_end = length
                        while pos < length:
                            next_nl = text.find("\n", pos)
                            if next_nl == -1:
                                next_nl = length
                            line = text[pos:next_nl].rstrip("\r")
                            c_indent = 0
                            while c_indent < 3 and c_indent < len(line) and line[c_indent] == " ":
                                c_indent += 1
                            c_len = 0
                            while c_indent + c_len < len(line) and line[c_indent + c_len] == ch:
                                c_len += 1
                            if c_len >= fence_len and line[c_indent + c_len :].strip(" \t") == "":
                                block_end = next_nl + 1 if next_nl < length else length
                                break
                            pos = next_nl + 1 if next_nl < length else length
                        segments.append((text[i:block_end], True))
                        i = block_end
                        plain_start = i
                        continue

        if text[i] == "`":
            tick_len = 0
            while i + tick_len < length and text[i + tick_len] == "`":
                tick_len += 1
            search = i + tick_len
            close_at = -1
            while search < length:
                if text[search] == "`":
                    run = 0
                    while search + run < length and text[search + run] == "`":
                        run += 1
                    if run == tick_len:
                        close_at = search + run
                        break
                    search += run
                else:
                    search += 1
            if close_at != -1:
                flush_plain(i)
                segments.append((text[i:close_at], True))
                i = close_at
                plain_start = i
                continue
            i += tick_len
            continue

        i += 1

    flush_plain(length)
    return segments


def strip_code_segments(text: str, repl: str = "") -> str:
    return "".join(repl if is_code else seg for seg, is_code in split_code_segments(text))


def _parse_markdown_link_at(text: str, start: int) -> tuple[int, int, str, str] | None:
    """Parse a CommonMark inline link starting at ``start``.

    Returns ``(start, end, label, href)`` or ``None``.
    """
    if start >= len(text) or text[start] != "[":
        return None
    if start > 0 and text[start - 1] == "\\":
        return None
    length = len(text)

    depth = 0
    i = start
    label_end = -1
    while i < length:
        ch = text[i]
        if ch == "\\" and i + 1 < length:
            i += 2
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                label_end = i
                break
        i += 1
    if label_end < 0 or label_end == start + 1:
        return None
    if label_end + 1 >= length or text[label_end + 1] != "(":
        return None

    pos = label_end + 2
    while pos < length and text[pos] in " \t\r\n":
        pos += 1
    if pos >= length:
        return None

    if text[pos] == "<":
        pos += 1
        dest_start = pos
        while pos < length and text[pos] not in (">", "\n"):
            if text[pos] == "\\" and pos + 1 < length:
                pos += 2
                continue
            pos += 1
        if pos >= length or text[pos] != ">":
            return None
        href = text[dest_start:pos]
        pos += 1
    else:
        dest_start = pos
        paren_depth = 0
        while pos < length:
            ch = text[pos]
            if ch == "\\" and pos + 1 < length:
                pos += 2
                continue
            if ch in " \t\r\n":
                break
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                if paren_depth == 0:
                    break
                paren_depth -= 1
            pos += 1
        href = text[dest_start:pos]
        if not href:
            return None

    after_dest = pos
    while pos < length and text[pos] in " \t\r\n":
        pos += 1
    if pos < length and text[pos] != ")":
        if pos == after_dest:
            return None
        quote = text[pos]
        if quote in ('"', "'", '('):
            close_quote = ")" if quote == "(" else quote
            pos += 1
            while pos < length and text[pos] != close_quote:
                if text[pos] == "\\" and pos + 1 < length:
                    pos += 2
                    continue
                pos += 1
            if pos >= length or text[pos] != close_quote:
                return None
            pos += 1
            while pos < length and text[pos] in " \t\r\n":
                pos += 1
        else:
            return None
    if pos >= length or text[pos] != ")":
        return None

    return (start, pos + 1, text[start + 1 : label_end], href)


def extract_markdown_links(text: str) -> list[tuple[int, int, str, str]]:
    """Return ``(start, end, label, href)`` for every inline markdown link in ``text``."""
    links: list[tuple[int, int, str, str]] = []
    i = 0
    length = len(text)
    while i < length:
        if text[i] == "[":
            parsed = _parse_markdown_link_at(text, i)
            if parsed is not None:
                links.append(parsed)
                i = parsed[1]
                continue
        i += 1
    return links


def replace_markdown_links(text: str, replacer: Any) -> str:
    """Replace inline markdown links in ``text`` using ``replacer(label, href) -> str``."""
    links = extract_markdown_links(text)
    if not links:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, label, href in links:
        if start > cursor:
            parts.append(text[cursor:start])
        parts.append(replacer(label, href))
        cursor = end
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value)
    stripped = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    lowered = stripped.lower()
    return " ".join(re.sub(r"[\W_]+", " ", lowered, flags=re.UNICODE).split())


def strip_thinking(text: str) -> str:
    without = THINKING.sub("", text)
    without = re.sub(r"^\s*<think>\s*", "", without, flags=re.IGNORECASE)
    return without.strip()


def strip_links(text: str) -> str:
    without_markdown = replace_markdown_links(text, lambda label, _href: label)
    return BARE_URL.sub("", without_markdown)


def first_sentences(text: str, *, limit: int = 420) -> str:
    flat = " ".join(strip_links(text).split())
    if not flat:
        return ""
    chosen: list[str] = []
    total = 0
    for part in SENTENCE.split(flat):
        piece = part.strip()
        if not piece:
            continue
        if chosen and total + len(piece) > limit:
            break
        chosen.append(piece)
        total += len(piece)
        if len(chosen) == 2:
            break
    return " ".join(chosen).strip() if chosen else flat[:limit].strip()


def corpus_sha(chunks: list[dict[str, Any]]) -> str:
    payload = json.dumps(chunks, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def chunk_digest(chunk: dict[str, Any]) -> str:
    payload = {
        "heading": chunk.get("heading"),
        "href": chunk.get("href"),
        "text": chunk.get("text"),
        "title": chunk.get("title"),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()
