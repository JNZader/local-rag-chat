"""Score the merged model with production retrieval and the production prompt.

Generation is greedy so the rubric does not move between runs. The browser
samples at the configured temperature; that gap is documented in the README.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from local_rag_ft.bridge import Bridge
from local_rag_ft.chat import apply_chat_template
from local_rag_ft.config import PREPARED_FILE, Project
from local_rag_ft.corpus import load_corpus
from local_rag_ft.gate import invented_count, refusals_broken, useful_count
from local_rag_ft.questions import auto_questions, changed_chunks, held_out_queries, load_eval_questions
from local_rag_ft.judge import JudgeFn, apply_judge
from local_rag_ft.score import (
    Rubric,
    check_citation_grounding,
    classify_faithfulness,
    faithfulness_breakdown,
    score_answer,
    slice_faithfulness_breakdown,
    slice_kind,
)
from local_rag_ft.textutil import corpus_sha, normalize, strip_thinking

Generate = Callable[[str, str], str]


def score_prepared(
    question: dict[str, Any],
    prepared: dict[str, Any],
    generate: Generate | None,
    rubric: Rubric | None = None,
) -> dict[str, Any]:
    if prepared["kind"] == "canned":
        answer = str(prepared["text"])
        chunks: list[dict[str, Any]] = []
        canned = True
    else:
        if generate is None:
            raise RuntimeError(f"{question['id']} needs the model and no generator was given")
        answer = strip_thinking(generate(str(prepared["system"]), str(prepared["question"])))
        chunks = list(prepared.get("chunks") or [])
        canned = False
    scored = score_answer(
        expect=question["expect"],
        answer=answer,
        chunks=chunks,
        key_facts=list(question.get("keyFacts") or []),
        rubric=rubric,
    )
    citation_grounding = check_citation_grounding(answer, chunks)
    record: dict[str, Any] = {
        "id": question["id"],
        "expect": question["expect"],
        "slice": slice_kind(question["expect"]),
        "questionSlice": question.get("slice"),
        "priorQuery": question.get("priorQuery"),
        "label": scored.label,
        "faithfulness": classify_faithfulness(question["expect"], scored.label),
        "query": question["query"],
        "locale": question["locale"],
        "matchedFacts": scored.matched_facts,
        "factCount": scored.fact_count,
        "canned": canned,
        "sourceIds": [chunk["id"] for chunk in chunks],
        "citationGrounding": citation_grounding,
        "answer": answer,
    }
    if question.get("relevantChunkIds") is not None:
        record["relevantChunkIds"] = list(question["relevantChunkIds"])
    return record


def _missing(exc: BaseException) -> bool:
    if type(exc).__name__ in {"RepositoryNotFoundError", "EntryNotFoundError", "RevisionNotFoundError"}:
        return True
    return getattr(getattr(exc, "response", None), "status_code", None) == 404


def previous_corpus(repo: str, revision: str) -> list[dict[str, Any]] | None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        print("huggingface_hub is not installed; no previous corpus")
        return None
    try:
        path = hf_hub_download(repo_id=repo, filename="corpus.json", revision=revision)
    except Exception as exc:  # noqa: BLE001 - classify below, re-raise anything but "not found"
        if _missing(exc):
            print(f"no previous corpus in {repo}@{revision}")
            return None
        raise
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    chunks = payload.get("chunks") if isinstance(payload, dict) else payload
    return chunks if isinstance(chunks, list) else None


def hf_generator(
    merged: Path,
    generation: dict[str, Any],
    *,
    fold_system: bool = False,
) -> Generate:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from local_rag_ft.train_lora import _preferred_dtype

    tokenizer = AutoTokenizer.from_pretrained(merged)
    model = AutoModelForCausalLM.from_pretrained(merged, torch_dtype=_preferred_dtype(), device_map="auto")
    model.eval()
    enable_thinking = bool(generation.get("enableThinking", False))

    def generate(system: str, question: str) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        encoded = apply_chat_template(
            tokenizer,
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=enable_thinking,
            fold_system=fold_system,
        )
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        prompt_len = encoded["input_ids"].shape[-1]
        output = model.generate(
            **encoded,
            max_new_tokens=int(generation["maxNewTokens"]),
            do_sample=False,
            repetition_penalty=float(generation["repetitionPenalty"]),
            pad_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(output[0][prompt_len:], skip_special_tokens=True)

    return generate


def _aggregate_citation_grounding(items: list[dict[str, Any]]) -> dict[str, Any]:
    cited = sum(int((item.get("citationGrounding") or {}).get("citedSentences", 0)) for item in items)
    grounded = sum(int((item.get("citationGrounding") or {}).get("groundedSentences", 0)) for item in items)
    ungrounded = sum(int((item.get("citationGrounding") or {}).get("ungroundedSentences", 0)) for item in items)
    return {
        "citedSentences": cited,
        "groundedSentences": grounded,
        "ungroundedSentences": ungrounded,
        "groundingRate": round((grounded / cited) if cited else 1.0, 4),
    }


def summarize(items: list[dict[str, Any]], *, judge_breakdown: dict[str, Any] | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total": len(items),
        "useful": useful_count(items),
        "invented": invented_count(items),
        "refusalsBroken": refusals_broken(items),
        "breakdown": faithfulness_breakdown(items),
        "bySlice": slice_faithfulness_breakdown(items),
        "citationGrounding": _aggregate_citation_grounding(items),
        "items": items,
    }
    if judge_breakdown is not None:
        summary["judgeBreakdown"] = judge_breakdown
    return summary


def run_eval(
    project: Project,
    *,
    generate: Generate | None = None,
    bridge: Bridge | None = None,
    previous: list[dict[str, Any]] | None | Callable[[str, str], list[dict[str, Any]] | None] = previous_corpus,
    merged: Path | None = None,
    judge: JudgeFn | None = None,
) -> dict[str, Any]:
    """Score every fixed question and every question about changed chunks."""
    fixed = [{**item, "group": "fixed"} for item in load_eval_questions(project.eval_questions_path)]
    chunks = load_corpus(project.corpus_path)
    manifest = project.manifest()
    repo = project.hf_repo
    revision = str(manifest["revision"])
    previous_chunks = previous(repo, revision) if callable(previous) else previous
    blocked = held_out_queries(fixed)
    auto = [
        question
        for question in auto_questions(changed_chunks(previous_chunks, chunks), project)
        if normalize(question["query"]) not in blocked
    ]
    questions = [*fixed, *auto]
    bridge = bridge or Bridge.from_project(project)
    prepared = bridge.prepare(
        [
            {
                "id": question["id"],
                "query": question["query"],
                "locale": question["locale"],
                "path": question.get("path") or "/",
                "priorQuery": question.get("priorQuery"),
            }
            for question in questions
        ]
    )
    by_id = {str(item["id"]): item for item in prepared}
    needs_model = any(by_id[question["id"]]["kind"] == "generate" for question in questions)
    if needs_model and generate is None:
        generate = hf_generator(
            merged or project.merged_dir,
            project.generation,
            fold_system=project.fold_system_into_user,
        )
    rubric = Rubric.from_project(project)
    fixed_items: list[dict[str, Any]] = []
    auto_items: list[dict[str, Any]] = []
    chunks_by_id: dict[str, list[dict[str, Any]]] = {}
    for question in questions:
        prep = by_id[question["id"]]
        chunks_by_id[str(question["id"])] = list(prep.get("chunks") or [])
        scored = score_prepared(question, prep, generate, rubric)
        (auto_items if question.get("group") == "auto" else fixed_items).append(scored)
    fixed_judge = apply_judge(fixed_items, judge, chunks_by_id) if judge is not None else None
    auto_judge = apply_judge(auto_items, judge, chunks_by_id) if (judge is not None and auto_items) else None
    return {
        "version": 1,
        "createdAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseModel": project.base_model,
        "repoId": repo,
        "previousRevision": revision,
        "corpusSha256": corpus_sha(chunks),
        "decoding": "greedy",
        "fixed": summarize(fixed_items, judge_breakdown=fixed_judge),
        "auto": summarize(auto_items, judge_breakdown=auto_judge),
        "gate": None,
    }


def write_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fixed = report["fixed"]
    print(
        f"useful {fixed['useful']}/{fixed['total']} invented {fixed['invented']} "
        f"refusals_broken {fixed['refusalsBroken']} auto {report['auto']['total']}"
    )


def prepared_path(project: Project) -> Path:
    return project.artifact(PREPARED_FILE)
