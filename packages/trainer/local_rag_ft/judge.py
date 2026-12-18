"""Optional dev-only LLM judge adapter.

Disabled by default so CI remains deterministic and zero-API-cost. When opted
in during local iteration, a judge classifies each answer as ``faithful``,
``unsupported``, or ``non_answer`` without altering the deterministic gate.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable

from local_rag_ft.score import Faithfulness, faithfulness_breakdown

VALID_VERDICTS = frozenset({"faithful", "unsupported", "non_answer"})


@dataclass(frozen=True)
class JudgeResult:
    verdict: Faithfulness
    reason: str
    model: str | None = None


JudgeFn = Callable[[dict[str, Any], str, list[dict[str, Any]]], JudgeResult]


def _judge_prompt(question: dict[str, Any], answer: str, chunks: list[dict[str, Any]]) -> str:
    sources = [
        {"id": c.get("id"), "title": c.get("title"), "href": c.get("href"), "text": c.get("text")}
        for c in chunks
    ]
    return (
        "You are evaluating a grounded RAG answer. Classify the answer into exactly one verdict:\n"
        '- "faithful": every claim is supported by SOURCES (or correctly refuses when expect="refusal").\n'
        '- "unsupported": contains unsupported claims, invented links, or answers when expect="refusal".\n'
        '- "non_answer": refuses or gives no answer when expect="answer" and SOURCES support an answer.\n'
        'Reply with strict JSON: {"verdict": "faithful"|"unsupported"|"non_answer", "reason": "short reason"}.\n'
        f"EXPECT: {question.get('expect', 'answer')}\n"
        f"QUESTION: {question.get('query', '')}\n"
        f"SOURCES: {json.dumps(sources, ensure_ascii=False)}\n"
        f"ANSWER: {answer}\n"
    )


def parse_judge_response(text: str, model: str | None = None) -> JudgeResult:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise ValueError(f"judge response did not contain JSON: {text[:120]}")
    payload = json.loads(cleaned[start : end + 1])
    verdict = str(payload.get("verdict") or "").strip()
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"invalid judge verdict {verdict!r}")
    reason = str(payload.get("reason") or "").strip()
    return JudgeResult(verdict=verdict, reason=reason, model=model)  # type: ignore[arg-type]


class OpenAICompatibleJudge:
    """Dev-only HTTP judge targeting any OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LOCAL_RAG_JUDGE_URL") or "").rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LOCAL_RAG_JUDGE_API_KEY", "")
        self.model = model or os.environ.get("LOCAL_RAG_JUDGE_MODEL") or "gpt-4o-mini"
        self.timeout_s = timeout_s
        if not self.base_url:
            raise ValueError(
                "LLM judge needs base_url or LOCAL_RAG_JUDGE_URL (e.g. https://api.openai.com/v1)"
            )

    def __call__(
        self,
        question: dict[str, Any],
        answer: str,
        chunks: list[dict[str, Any]],
    ) -> JudgeResult:
        url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "messages": [{"role": "user", "content": _judge_prompt(question, answer, chunks)}],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        content = str(payload["choices"][0]["message"]["content"])
        return parse_judge_response(content, model=self.model)


def apply_judge(
    items: list[dict[str, Any]],
    judge: JudgeFn,
    chunks_by_id: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, dict[str, int]]:
    """Attach optional ``judge`` verdicts to items and return their faithfulness breakdown."""
    verdict_rows: list[dict[str, Any]] = []
    for item in items:
        chunks = (chunks_by_id or {}).get(str(item["id"]), [])
        result = judge(item, str(item.get("answer") or ""), chunks)
        item["judge"] = {
            "verdict": result.verdict,
            "reason": result.reason,
            "model": result.model,
        }
        verdict_rows.append({"expect": item.get("expect", "answer"), "judgeVerdict": result.verdict})
    return faithfulness_breakdown(verdict_rows, verdict_key="judgeVerdict")
