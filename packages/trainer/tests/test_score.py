from local_rag_ft.score import Rubric, has_invented_url, is_greeting_answer, is_refusal, score_answer

REFUSAL = "I have no published source for that."
CHUNK = {
    "id": "en:doc:widgets:0",
    "href": "/products/widgets",
    "text": "Widgets are reusable components with a CLI.",
    "title": "Widgets",
    "heading": None,
    "citation": "Widgets",
}


def test_grounded_facts_are_faithful_and_a_missing_fact_is_partial():
    answer = "Reusable components with a CLI. [Widgets](/products/widgets)"
    full = score_answer(expect="answer", answer=answer, chunks=[CHUNK], key_facts=["reusable components", "CLI"])
    assert full.label == "faithful"
    partial = score_answer(expect="answer", answer=answer, chunks=[CHUNK], key_facts=["reusable components", "8406 tests"])
    assert partial.label == "partial"
    assert partial.matched_facts == 1 and partial.fact_count == 2


def test_url_outside_the_sources_is_invented_even_with_the_facts():
    scored = score_answer(expect="answer", answer="A CLI. [note](https://evil.example/secret)", chunks=[CHUNK], key_facts=["CLI"])
    assert scored.label == "invented"


def test_a_url_inside_the_chunk_text_is_grounded():
    chunk = {**CHUNK, "text": "See https://example.com/ref for details."}
    assert not has_invented_url("Docs: https://example.com/ref.", [chunk])
    assert has_invented_url("Docs: https://example.com/other", [chunk])


def test_trailing_slash_matches_the_chunk_href():
    assert not has_invented_url("[w](/products/widgets/)", [CHUNK])


def test_allowed_static_paths_are_not_invented():
    rubric = Rubric(allowed_paths=("/pricing", "/legal/*"))
    kwargs = dict(expect="answer", chunks=[CHUNK], key_facts=["CLI"], rubric=rubric)
    assert score_answer(answer="A CLI [p](/pricing)", **kwargs).label == "faithful"
    assert score_answer(answer="A CLI [t](/legal/terms)", **kwargs).label == "faithful"
    assert score_answer(answer="A CLI [x](/other)", **kwargs).label == "invented"


def test_refusal_phrase_and_the_sentinel():
    assert score_answer(expect="refusal", answer=REFUSAL, chunks=[CHUNK], key_facts=[]).label == "refusal-correct"
    assert score_answer(expect="refusal", answer="NO_EVIDENCE", chunks=[], key_facts=[]).label == "refusal-correct"
    assert score_answer(expect="answer", answer=REFUSAL, chunks=[CHUNK], key_facts=["CLI"]).label == "refusal-wrong"
    assert score_answer(expect="refusal", answer="It costs 20 dollars.", chunks=[CHUNK], key_facts=[]).label == "refusal-wrong"


def test_rubric_uses_every_configured_refusal_text_and_sentinel():
    rubric = Rubric(refusal_texts=(REFUSAL, "No tengo una fuente publicada sobre eso."), no_evidence="NO_EVIDENCE_X")
    assert is_refusal("No tengo una fuente publicada sobre eso.", rubric)
    assert is_refusal("NO_EVIDENCE_X", rubric)
    assert not is_refusal("NO_EVIDENCE", rubric)


def test_invented_url_beats_a_refusal_phrase():
    scored = score_answer(expect="refusal", answer=f"{REFUSAL} [mail](https://evil.example/a)", chunks=[CHUNK], key_facts=[])
    assert scored.label == "invented"


def test_greetings():
    rubric = Rubric(greeting_sentinel="GREETING_X")
    assert score_answer(expect="greeting", answer="GREETING_X", chunks=[], key_facts=[], rubric=rubric).label == "faithful"
    assert score_answer(expect="greeting", answer="Hello! Ask me anything.", chunks=[], key_facts=[]).label == "faithful"
    assert score_answer(expect="greeting", answer="Unrelated statement.", chunks=[], key_facts=[]).label == "partial"
    assert score_answer(expect="greeting", answer="hello https://evil.example", chunks=[], key_facts=[]).label == "invented"
    assert not is_greeting_answer("hello " + "x" * 200)
    assert not is_greeting_answer(REFUSAL)


def test_rubric_from_project(project):
    rubric = Rubric.from_project(project)
    assert "No tengo una fuente publicada sobre eso." in rubric.refusal_texts
    assert rubric.no_evidence == "NO_EVIDENCE_X"
    assert rubric.allowed_paths == ("/docs", "/legal/*")
