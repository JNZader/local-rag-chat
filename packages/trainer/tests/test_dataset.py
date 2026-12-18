import json
from copy import deepcopy

import pytest

from local_rag_ft.dataset import DEFAULT_TEMPLATES, TeacherDisabled, build_dataset, templates_for, write_split
from local_rag_ft.questions import load_eval_questions
from local_rag_ft.score import Rubric, score_answer
from local_rag_ft.textutil import normalize


def chunk(slug: str, locale: str, text: str = "Generates services. 8406 tests.") -> dict:
    return {
        "id": f"{locale}:doc:{slug}:0",
        "locale": locale,
        "kind": "doc",
        "slug": slug,
        "title": slug,
        "heading": "At a glance",
        "text": text,
        "href": f"/p/{slug}" if locale == "en" else f"/es/p/{slug}",
        "citation": slug,
    }


def corpus() -> list[dict]:
    return [chunk(slug, locale) for slug in ("alpha", "beta", "gamma", "delta") for locale in ("en", "es")]


def render(items: list[dict]) -> dict[str, tuple[str, str]]:
    return {
        item["id"]: (f"sys:{item['preferSlug']}:{len(item['chunks'])}", f'QUESTION:\n"""\n{item["query"]}\n"""')
        for item in items
    }


def test_refusal_ratio_covers_every_reason_and_stays_near_a_quarter(project):
    split = build_dataset(project, corpus(), render=render)
    assert 0.20 <= split.refusal_ratio <= 0.30
    reasons = {example.reason for example in split.train if example.kind == "refusal"}
    assert reasons == set(project.refusal_reasons)
    for example in split.train:
        if example.kind == "refusal":
            assert example.answer == project.refusal_text(example.locale)
    assert split.heldout
    assert {e.id for e in split.train}.isdisjoint(e.id for e in split.heldout)


def test_refusal_text_is_per_locale(project):
    split = build_dataset(project, corpus(), render=render)
    answers = {(e.locale, e.answer) for e in split.train if e.kind == "refusal"}
    assert ("es", "No tengo una fuente publicada sobre eso.") in answers
    assert ("en", "I have no published source for that.") in answers


def test_same_seed_builds_the_same_rows_and_another_seed_differs(project):
    first = build_dataset(project, corpus(), render=render)
    second = build_dataset(project, corpus(), render=render)
    assert [e.row() for e in first.train] == [e.row() for e in second.train]
    project.config["trainer"]["seed"] = 99
    third = build_dataset(project, corpus(), render=render)
    assert [e.row() for e in third.train] != [e.row() for e in first.train]


def test_answers_cite_only_the_chunk_href_and_score_faithful(project):
    split = build_dataset(project, corpus(), render=render)
    answer = next(e for e in split.train if e.kind == "answer")
    assert any(chunk["href"] in answer.answer for chunk in answer.chunks)
    assert 'QUESTION:\n"""\n' in answer.question
    scored = score_answer(expect="answer", answer=answer.answer, chunks=list(answer.chunks), key_facts=["8406"], rubric=Rubric())
    assert scored.label == "faithful"


def test_greetings_use_configured_replies_per_locale(project):
    split = build_dataset(project, corpus(), render=render)
    replies = {e.locale: e.answer for e in split.train if e.kind == "greeting"}
    assert replies == {"en": "Hi. Ask about the docs.", "es": "Hola. Pregunta sobre la documentación."}


def test_held_out_eval_questions_never_enter_the_dataset(project):
    blocked = "What do the published sources say about widget?"
    rows = build_dataset(
        project,
        [chunk("widget", "en"), chunk("widget", "es")],
        render=render,
        eval_questions=[{"id": "held", "query": blocked, "locale": "en", "expect": "answer"}],
    )
    queries = {normalize(e.query) for e in [*rows.train, *rows.heldout]}
    assert normalize(blocked) not in queries


def test_the_shipped_eval_questions_are_excluded(project):
    questions = load_eval_questions(project.eval_questions_path)
    split = build_dataset(project, corpus(), render=render, eval_questions=questions)
    queries = {normalize(e.query) for e in [*split.train, *split.heldout]}
    assert not queries & {normalize(q["query"]) for q in questions}


def test_teacher_flag_does_not_call_a_model(project):
    with pytest.raises(TeacherDisabled):
        build_dataset(project, corpus(), render=render, teacher=True)


def test_templates_are_configurable_and_contain_no_site_specific_wording(project):
    project.config["trainer"]["dataset"] = {"answerQueries": {"en": ["Explain {title}."], "es": ["Explica {title}."]}, "headingQueries": {"en": [], "es": []}}
    split = build_dataset(project, corpus(), render=render)
    queries = {e.query for e in split.train if e.kind == "answer"} | {e.query for e in split.heldout}
    assert queries and all(q.startswith(("Explain ", "Explica ")) for q in queries)
    text = json.dumps(DEFAULT_TEMPLATES).lower()
    for word in ("portfolio", "sanity", "universidad", "apigen"):
        assert word not in text


def test_unknown_locales_fall_back_to_the_default_locale_templates(project):
    chunks = [chunk("alpha", "pt"), chunk("beta", "pt"), chunk("gamma", "pt")]
    project.config["locales"]["supported"].append("pt")
    split = build_dataset(project, chunks, render=render)
    assert any(e.kind == "answer" and e.locale == "pt" for e in [*split.train, *split.heldout])


def test_every_required_reason_must_be_producible(project):
    project.config["trainer"]["refusalReasons"] = ["price", "nonexistent_reason"]
    with pytest.raises(RuntimeError, match="nonexistent_reason"):
        build_dataset(project, corpus(), render=render)


def test_chunks_with_sensitive_text_do_not_seed_refusal_templates(project):
    chunks = [chunk("alpha", "en", text="The price is 5 USD."), chunk("beta", "en")]
    split = build_dataset(project, chunks, render=render)
    slugs = {e.prefer_slug for e in split.train if e.kind == "refusal" and e.prefer_slug}
    assert "alpha" not in slugs


def test_write_split_emits_chat_messages(project, tmp_path):
    split = build_dataset(project, corpus(), render=render)
    write_split(split, tmp_path / "t.jsonl", tmp_path / "h.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert len(rows) == len(split.train)
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]


def test_templates_for_does_not_mutate_the_defaults(project):
    before = deepcopy(DEFAULT_TEMPLATES)
    project.config["trainer"]["dataset"] = {"heldoutEvery": 3}
    assert templates_for(project)["heldoutEvery"] == 3
    assert DEFAULT_TEMPLATES == before
