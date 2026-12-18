import pytest

from local_rag_ft.gate import decide, required_useful


def items(label, count, expect="answer"):
    return [{"expect": expect, "label": label} for _ in range(count)]


def test_default_threshold_is_two_thirds_of_any_question_count():
    assert required_useful(12, None, None) == 8
    assert required_useful(5, None, None) == 4
    assert required_useful(30, None, None) == 20
    assert required_useful(1, None, None) == 1


def test_absolute_and_ratio_thresholds_combine():
    assert required_useful(12, 8, None) == 8
    assert required_useful(12, None, 0.5) == 6
    assert required_useful(12, 9, 0.5) == 9
    assert required_useful(40, 9, 0.5) == 20
    assert required_useful(0, None, None) == 0


@pytest.mark.parametrize("total", [3, 5, 12, 25, 100])
def test_gate_scales_with_the_number_of_questions(total):
    needed = required_useful(total, None, None)
    passing = decide(fixed_items=items("faithful", needed) + items("partial", total - needed), auto_items=[], previous_invented=None)
    failing = decide(fixed_items=items("faithful", needed - 1) + items("partial", total - needed + 1), auto_items=[], previous_invented=None)
    assert passing.passed and passing.required_useful == needed and passing.total == total
    assert not failing.passed


def test_gate_passes_at_the_floor_without_a_previous_model():
    decision = decide(fixed_items=items("faithful", 8) + items("partial", 4), auto_items=[], previous_invented=None, min_useful=8)
    assert decision.passed and decision.useful == 8


def test_gate_rejects_low_score_regression_and_broken_refusal():
    low = decide(fixed_items=items("faithful", 7) + items("partial", 5), auto_items=[], previous_invented=0, min_useful=8)
    assert not low.passed and "below the required 8" in low.reasons[0]
    regression = decide(fixed_items=items("faithful", 8) + items("invented", 2), auto_items=[], previous_invented=1, min_useful=8)
    assert not regression.passed and any("exceeds 1" in reason for reason in regression.reasons)
    broken = decide(fixed_items=items("faithful", 8) + items("refusal-wrong", 1, "refusal"), auto_items=[], previous_invented=0, min_useful=8)
    assert not broken.passed and broken.refusals_broken
    equal = decide(fixed_items=items("faithful", 8) + items("invented", 1), auto_items=[], previous_invented=1, min_useful=8)
    assert equal.passed


def test_refusal_check_can_be_disabled():
    decision = decide(fixed_items=items("faithful", 8) + items("refusal-wrong", 1, "refusal"), auto_items=[], previous_invented=None, min_useful=8, require_refusals=False)
    assert decision.passed


def test_new_content_with_an_invented_url_blocks_publish_unless_allowed():
    kwargs = dict(fixed_items=items("faithful", 12), previous_invented=0, min_useful=8)
    assert not decide(auto_items=items("invented", 1), **kwargs).passed
    assert decide(auto_items=items("invented", 1), max_auto_invented=1, **kwargs).passed
    assert decide(auto_items=items("faithful", 3), **kwargs).passed


def test_an_empty_question_set_never_passes():
    decision = decide(fixed_items=[], auto_items=[], previous_invented=None)
    assert not decision.passed and "no evaluation questions" in decision.reasons[0]
