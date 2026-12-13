"""Coverage for the number-validator hyphen false-positive fix.

A hyphen directly glued onto a preceding letter ("top-5", "COVID-19") is a
hyphenated label, not a minus sign - the old `-?\\d...` regex parsed "top-5"
as the number -5.0, which never matches any real evidence number, so any
insight mentioning "top-5 employers" (exactly the phrasing `_template_outlook`
itself uses) failed validation and silently fell back to the template brief.
"""

import re

from src.scout.nodes.brief import (
    _NUMBER_RE,
    _STRUCTURAL_LABEL_NUMBERS,
    _validate_narrative,
    write_brief,
)
from src.scout.nodes.stats import compute_stats
from src.scout.schemas import BriefNarrative, MarketBrief, NarrativeInsight
from src.scout.state import HiringRequest, Posting


def _numbers(text: str) -> list[str]:
    return [m.group() for m in _NUMBER_RE.finditer(text)]


# ---------------------------------------------------------------------------
# _NUMBER_RE itself
# ---------------------------------------------------------------------------


def test_hyphen_after_letter_is_not_a_minus_sign():
    assert _numbers("top-5 employers hold 40% of postings") == ["5", "40"]


def test_covid_19_is_not_parsed_as_negative_nineteen():
    assert _numbers("COVID-19 delayed hiring") == ["19"]


def test_p25_p75_hyphen_extraction_is_unaffected():
    """The hyphen between P25 and P75 is never followed directly by a digit
    (it's followed by the letter "P"), so this was never actually at risk -
    confirming the fix doesn't regress this existing, already-correct case."""
    assert _numbers("P25-P75 spread") == ["25", "75"]


def test_genuine_negative_number_after_space_is_still_negative():
    assert _numbers("it was -19 degrees") == ["-19"]


def test_genuine_negative_number_at_string_start_is_still_negative():
    assert _numbers("-5 is below zero") == ["-5"]


# ---------------------------------------------------------------------------
# Structural label set: "top-5"/"top 5" never needs to match real evidence.
# ---------------------------------------------------------------------------


def test_five_is_a_structural_label_number():
    assert 5.0 in _STRUCTURAL_LABEL_NUMBERS


# ---------------------------------------------------------------------------
# _validate_narrative: "top-5 employers" must never fail validation just
# because "5" (or, before the fix, "-5") isn't itself a real evidence number.
# ---------------------------------------------------------------------------


def test_top_5_phrasing_in_an_insight_passes_validation():
    """"5" from "top-5" is only ever valid because it's in
    `_STRUCTURAL_LABEL_NUMBERS` (merged in by `_valid_numbers`, same as the
    real pipeline does) - this test would fail even with the hyphen fix if
    the old `-?\\d...` regex still misread "-5" as negative, since -5.0 is
    nowhere close to +5.0 within the validator's tolerance."""
    valid = _STRUCTURAL_LABEL_NUMBERS | {60.0, 40.0}
    narrative = BriefNarrative(
        summary="60 relevant postings were found (n=60).",
        insights=[
            NarrativeInsight(
                dimension="demand",
                text="60 relevant postings were found, with top-5 employers holding 40% of postings (n=60).",
            ),
        ],
        outlook_level="Competitive",
        outlook_reason="60 relevant postings, top-5 employers hold 40%.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, valid, set())
    assert error is None


def test_top_5_phrasing_with_space_also_passes_validation():
    valid = _STRUCTURAL_LABEL_NUMBERS | {60.0, 40.0}
    narrative = BriefNarrative(
        summary="60 relevant postings were found (n=60).",
        insights=[
            NarrativeInsight(
                dimension="demand",
                text="60 relevant postings were found, with the top 5 employers holding 40% of postings (n=60).",
            ),
        ],
        outlook_level="Competitive",
        outlook_reason="60 relevant postings.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, valid, set())
    assert error is None


def test_covid_19_style_hyphenated_number_in_insight_passes_validation():
    """A hyphenated label the validator has no special-case for at all (not
    "top-N") must still not be misread as a negative number - the fix is
    general (the regex itself), not a hardcoded allowlist of phrases. "19" is
    included directly in `valid` here (standing in for a real evidence
    number) specifically to isolate that claim: this test would fail even
    with a correct value if the old regex still extracted "-19" instead."""
    narrative = BriefNarrative(
        summary="60 relevant postings were found (n=60).",
        insights=[
            NarrativeInsight(
                dimension="demand",
                text="Hiring for COVID-19 response roles slowed, but 19 of 60 postings remain open (n=60).",
            ),
        ],
        outlook_level="Competitive",
        outlook_reason="60 relevant postings.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, {60.0, 19.0}, set())
    assert error is None


def test_genuinely_invented_negative_number_still_fails_validation():
    """The fix must not make the validator blind to real invented numbers -
    a negative number with no letter directly before the hyphen is still
    checked against the evidence as before."""
    narrative = BriefNarrative(
        summary="60 relevant postings were found (n=60).",
        insights=[
            NarrativeInsight(dimension="demand", text="Demand fell by -17% this quarter (n=60)."),
        ],
        outlook_level="Competitive",
        outlook_reason="60 relevant postings.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, {60.0}, set())
    assert error is not None
    assert "-17" in error


# ---------------------------------------------------------------------------
# End-to-end via write_brief: "top-5" phrasing must not trigger the template
# fallback (which is exactly what the false positive used to cause).
# ---------------------------------------------------------------------------


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


def _brief_state() -> dict:
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR"),
        "postings": [_posting(id=f"p{i}") for i in range(60)],
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
        "skills": [],
    }
    state.update(compute_stats(state))
    return state


class _FixedNarrativeRunnable:
    def __init__(self, narrative: BriefNarrative):
        self._narrative = narrative

    def invoke(self, *a, **kw):
        return self._narrative


def test_write_brief_does_not_fall_back_to_template_over_top_5_phrasing(monkeypatch):
    state = _brief_state()
    stats = state["stats"]
    narrative = BriefNarrative(
        summary=f"{stats.n_relevant} relevant postings were found (n={stats.n_relevant}).",
        insights=[
            NarrativeInsight(
                dimension="demand",
                text=(
                    f"{stats.n_relevant} relevant postings were found, with top-5 employers "
                    f"holding a share of postings (n={stats.n_relevant})."
                ),
            ),
        ],
        outlook_level="Competitive",
        outlook_reason=f"{stats.n_relevant} relevant postings, top-5 employer concentration noted.",
        recommended_title="Data Analyst",
    )
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _FixedNarrativeRunnable(narrative)
    )
    out = write_brief(state)
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert brief.run_notes.model_used != "template (no LLM)"
    assert not any("template brief used" in a for a in brief.run_notes.assumptions)
