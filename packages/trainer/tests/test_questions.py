import json

import pytest

from local_rag_ft.config import ConfigError
from local_rag_ft.questions import auto_questions, changed_chunks, held_out_queries, key_facts_for, load_eval_questions


def question(i, **extra):
    return {"id": f"q{i}", "locale": "en", "query": f"question {i}?", "expect": "answer", "keyFacts": ["fact"], **extra}


def write(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.mark.parametrize("count", [1, 5, 12, 40])
def test_any_number_of_questions_is_valid(tmp_path, count):
    write(tmp_path / "q.json", {"questions": [question(i) for i in range(count)]})
    assert len(load_eval_questions(tmp_path / "q.json")) == count


def test_bare_list_and_defaults(tmp_path):
    write(tmp_path / "q.json", [{k: v for k, v in question(1).items()}])
    loaded = load_eval_questions(tmp_path / "q.json")
    assert loaded[0]["path"] == "/"


def test_fixture_file_loads(workspace):
    questions = load_eval_questions(workspace / "eval-questions.json")
    assert [q["expect"] for q in questions] == ["answer", "answer", "refusal", "refusal", "greeting"]


@pytest.mark.parametrize(
    "payload, message",
    [
        ([], "at least one"),
        ({"questions": ["x"]}, "must be an object"),
        ([question(1, expect="maybe")], "expect"),
        ([{**question(1), "query": ""}], "query"),
        ([question(1), question(1)], "duplicate"),
        ([question(1, keyFacts=[])], "needs keyFacts"),
        ([question(1, keyFacts="x")], "keyFacts"),
    ],
)
def test_invalid_questions_are_rejected(tmp_path, payload, message):
    write(tmp_path / "q.json", payload)
    with pytest.raises(ConfigError, match=message):
        load_eval_questions(tmp_path / "q.json")


def chunk(id_, text, **extra):
    return {"id": id_, "locale": "en", "kind": "doc", "slug": "s", "title": "T", "heading": None, "text": text, "href": "/s", "citation": "T", **extra}


def test_changed_chunks_follow_text_edits():
    original = chunk("a", "one")
    assert changed_chunks([original], [original]) == []
    assert changed_chunks(None, [original]) == []
    edited, added = chunk("a", "two"), chunk("b", "three")
    assert [c["id"] for c in changed_chunks([original], [edited, added])] == ["a", "b"]


def test_held_out_queries_are_normalized():
    assert held_out_queries([{"query": "Where, EXACTLY?"}]) == {"where exactly"}


def test_key_facts_prefer_numbers_then_long_words_then_title():
    assert key_facts_for(chunk("a", "Costs 12 USD and 3.5 more 7 8")) == ["12", "3.5", "7"]
    assert key_facts_for(chunk("a", "no big but elephants and giraffes")) == ["elephants", "giraffes"]
    assert key_facts_for(chunk("a", "a b", title="Title")) == ["Title"]


def test_auto_questions_use_configured_templates_and_cap(project):
    chunks = [chunk(f"c{i}", "text 5", slug=f"s{i}", title=f"Doc {i}") for i in range(30)]
    questions = auto_questions(chunks, project)
    assert len(questions) == 24
    assert questions[0]["query"] == "What do the docs say about Doc 0?"
    assert questions[0]["path"] == "/products/s0"
    assert questions[0]["group"] == "auto"
    assert len(auto_questions(chunks, project, cap=3)) == 3
    es = auto_questions([chunk("e", "x 1", locale="es")], project)[0]
    assert es["path"] == "/products/s"  # falls back to the default locale's path template
