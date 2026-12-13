"""assess_clarity's restricted clarity rule (only role/location ever trigger a
question — never seniority/skills/tools/industry/work mode/salary/currency)
and clarify()'s safe answer-merge (vague answers never overwrite an
already-parsed field; a known country is never silently cleared).
"""

from src.scout.nodes.clarify import _is_vague, _merge_answers, _route_question, assess_clarity
from src.scout.state import HiringRequest


def _request(**overrides) -> HiringRequest:
    base = dict(role="Data Analyst", location="Bangalore", country="in", currency="INR")
    base.update(overrides)
    return HiringRequest(**base)


# ---------------------------------------------------------------------------
# assess_clarity
# ---------------------------------------------------------------------------


def test_data_analyst_bangalore_is_clear_with_no_questions():
    out = assess_clarity({"request": _request()})
    assert out["clarity"].is_clear is True
    assert out["clarity"].questions == []


def test_ambiguous_role_and_region_both_produce_questions():
    out = assess_clarity({"request": HiringRequest(role="Engineer", location="Texas")})
    assert out["clarity"].is_clear is False
    assert 1 <= len(out["clarity"].questions) <= 3


# ---------------------------------------------------------------------------
# _route_question / _is_vague
# ---------------------------------------------------------------------------


def test_route_question_ignores_non_role_location_country_questions():
    assert _route_question("What's your preferred salary range?") is None
    assert _route_question("Do you need remote or onsite?") is None
    assert _route_question("Which specific Engineer discipline do you mean?") == "role"
    assert _route_question("Which specific city should we focus on?") == "location"


def test_is_vague_matches_whole_words_only():
    assert _is_vague("no preference") is True
    assert _is_vague("any") is True
    assert _is_vague("") is True
    assert _is_vague("Bangalore") is False
    assert _is_vague("Company") is False  # must not match "any" as a bare substring
    assert _is_vague("Dallas") is False  # must not match "all" as a bare substring


# ---------------------------------------------------------------------------
# _merge_answers: vague answers / unroutable questions / country preservation
# ---------------------------------------------------------------------------


def test_vague_answers_never_overwrite_role_location_or_country():
    request = _request()
    pairs = [
        ("Which specific city should we focus on?", "no preference"),
        ("Which specific Engineer discipline do you mean?", "not sure"),
    ]
    merged = _merge_answers(request, pairs)
    assert merged == request


def test_unroutable_question_is_ignored_not_defaulted_to_location():
    request = _request()
    pairs = [("What's your preferred work mode?", "remote")]
    merged = _merge_answers(request, pairs)
    assert merged.location == request.location


def test_merge_never_clears_a_known_country():
    request = _request(role="Engineer", location="Texas", country="us")
    pairs = [("Which specific Engineer discipline do you mean?", "Software Engineer")]
    merged = _merge_answers(request, pairs)
    assert merged.country == "us"
