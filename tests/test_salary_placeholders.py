"""Coverage for the "LLM never writes salary figures" fix.

A live run saw Gemini degenerate into an endless whitespace loop exactly
when trying to reproduce a formatted money string like "₹15.25 LPA" in its
own output. The fix: the LLM never writes a salary figure (formatted or
raw) at all - it writes a literal `{salary_median}`/`{salary_p25}`/
`{salary_p75}`/`{salary_band}` placeholder token instead, and code
substitutes the real `format_money(...)` value (or "not enough disclosed
salaries") in afterward, once validation confirms the token was used.
"""

import pytest

from src.scout.nodes.brief import (
    _dedupe_salary_band_phrase,
    _find_raw_salary_leak,
    _raw_salary_values,
    _salary_placeholder_values,
    _substitute_salary_placeholders,
    _validate_narrative,
    write_brief,
)
from src.scout.nodes.stats import compute_stats
from src.scout.prompts import BRIEF_RETRY_SUFFIX, BRIEF_SYSTEM_PROMPT, build_brief_evidence
from src.scout.render import format_money
from src.scout.schemas import BriefNarrative, MarketBrief, NarrativeInsight
from src.scout.state import HiringRequest, MarketStats, Posting


def _stats(**overrides) -> MarketStats:
    base = dict(
        n_relevant=50, pct_last_7d=10.0, pct_last_30d=40.0, top_employers=[],
        salary_n=10, salary_disclosed_pct=20.0, salary_median=1_525_000.0,
        salary_p25=1_400_000.0, salary_p75=1_725_000.0, currency="INR", period="annual",
    )
    base.update(overrides)
    return MarketStats(**base)


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


# ---------------------------------------------------------------------------
# format_money: no ₹ in evidence, and no special Unicode spaces anywhere
# ---------------------------------------------------------------------------


def test_format_money_never_contains_special_unicode_spaces():
    for value, currency in [(1_525_000, "INR"), (85_000, "USD"), (85_000, "GBP"), (85_000, "JPY")]:
        text = format_money(value, currency)
        assert " " not in text
        assert " " not in text


def test_evidence_sent_to_llm_has_no_rupee_symbol_or_formatted_salary_strings():
    stats = _stats()
    request = HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR")
    evidence = build_brief_evidence(request, stats, [], {"n_relevant": 50})
    assert "₹" not in evidence
    assert "salary_median_formatted" not in evidence
    assert "salary_p25_formatted" not in evidence
    assert "salary_p75_formatted" not in evidence
    # The raw numeric value is still there - just never pre-formatted for the LLM to copy.
    assert "1525000" in evidence


def test_brief_system_prompt_tells_llm_to_use_placeholder_tokens():
    assert "{salary_median}" in BRIEF_SYSTEM_PROMPT
    assert "{salary_p25}" in BRIEF_SYSTEM_PROMPT
    assert "{salary_p75}" in BRIEF_SYSTEM_PROMPT
    assert "{salary_band}" in BRIEF_SYSTEM_PROMPT
    assert "salary_median_formatted" not in BRIEF_SYSTEM_PROMPT


def test_retry_suffix_format_call_never_raises_keyerror():
    """BRIEF_RETRY_SUFFIX contains literal {salary_median}-style tokens as
    text, not real format fields - they must be escaped ({{...}}) so
    .format(error=...) doesn't try (and fail) to look them up."""
    formatted = BRIEF_RETRY_SUFFIX.format(error="some validation error")
    assert "{salary_median}" in formatted
    assert "some validation error" in formatted


# ---------------------------------------------------------------------------
# Placeholder substitution
# ---------------------------------------------------------------------------


def test_substitute_salary_placeholders_inserts_real_formatted_values():
    stats = _stats()
    values = _salary_placeholder_values(stats)
    text = "Median pay is {salary_median}, P25-P75 is {salary_p25} to {salary_p75}."
    result = _substitute_salary_placeholders(text, values)
    assert "{salary_median}" not in result
    assert format_money(stats.salary_median, stats.currency) in result
    assert format_money(stats.salary_p25, stats.currency) in result


def test_substitute_salary_placeholders_uses_not_enough_data_when_salary_missing():
    values = _salary_placeholder_values(None)
    text = "Pay is {salary_median}, band is {salary_band}."
    result = _substitute_salary_placeholders(text, values)
    assert result == "Pay is not enough disclosed salaries, band is not enough disclosed salaries."


# ---------------------------------------------------------------------------
# Validation: placeholders pass, raw salary numbers are rejected
# ---------------------------------------------------------------------------


def test_validate_narrative_passes_when_llm_uses_placeholder():
    stats = _stats()
    raw_salary_values = _raw_salary_values(stats)
    narrative = BriefNarrative(
        summary="50 postings found (n=50). Median pay is {salary_median} (n=10).",
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(dimension="compensation", text="Median pay is {salary_median} (n=10)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, {50.0, 10.0}, raw_salary_values)
    assert error is None


def test_validate_narrative_rejects_raw_salary_figure_written_directly():
    """Even though 1525000.0 IS a real, valid evidence number, writing it
    directly instead of using {salary_median} must still fail validation."""
    stats = _stats()
    raw_salary_values = _raw_salary_values(stats)
    valid_numbers = {50.0, 10.0, 1_525_000.0}  # the raw salary IS otherwise "valid" evidence
    narrative = BriefNarrative(
        summary="50 postings found (n=50).",
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(dimension="compensation", text="Median pay is 1525000 (n=10)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, valid_numbers, raw_salary_values)
    assert error is not None
    assert "placeholder" in error.lower()


def test_validate_narrative_rejects_raw_salary_figure_in_summary_too():
    stats = _stats()
    raw_salary_values = _raw_salary_values(stats)
    narrative = BriefNarrative(
        summary="Median pay here is 1525000, across 50 postings (n=50).",
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(dimension="compensation", text="Pay is {salary_median} (n=10)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    error = _validate_narrative(narrative, {50.0, 10.0, 1_525_000.0}, raw_salary_values)
    assert error is not None
    assert "placeholder" in error.lower()


def test_find_raw_salary_leak_ignores_unrelated_numbers():
    raw_salary_values = {1_525_000.0}
    assert _find_raw_salary_leak("50 postings found (n=50).", raw_salary_values) is None
    leaked = _find_raw_salary_leak("Median pay is 1525000 across the market.", raw_salary_values)
    assert leaked == "1525000"


# ---------------------------------------------------------------------------
# _dedupe_salary_band_phrase: "use EITHER the range OR the band, never both
# in one sentence" (BRIEF_SYSTEM_PROMPT rule 3) is prompt-level guidance the
# LLM can still ignore - this is the deterministic backstop.
# ---------------------------------------------------------------------------


def test_dedupe_removes_band_phrase_when_range_already_stated():
    text = (
        "Disclosed salaries range from {salary_p25} to {salary_p75}, with a salary band of "
        "{salary_band}, based on 17 postings (n=17)."
    )
    result = _dedupe_salary_band_phrase(text)
    assert "{salary_band}" not in result
    assert "{salary_p25}" in result and "{salary_p75}" in result
    # No leftover double spaces/dangling comma from the removed clause.
    assert "  " not in result
    assert ", based on" in result


def test_dedupe_leaves_band_only_sentence_untouched():
    text = "The salary band is {salary_band} based on limited data (n=3)."
    assert _dedupe_salary_band_phrase(text) == text


def test_dedupe_leaves_range_only_sentence_untouched():
    text = "Pay ranges from {salary_p25} to {salary_p75} across 10 postings (n=10)."
    assert _dedupe_salary_band_phrase(text) == text


def test_dedupe_only_affects_the_sentence_with_the_duplicate():
    """A band mention in a DIFFERENT sentence from the range must survive -
    only the sentence that actually repeats itself gets cleaned up."""
    text = (
        "Disclosed salaries range from {salary_p25} to {salary_p75} (n=17). "
        "Recommended salary band: {salary_band}."
    )
    result = _dedupe_salary_band_phrase(text)
    assert "{salary_band}" in result
    assert "{salary_p25}" in result and "{salary_p75}" in result


def test_write_brief_removes_duplicate_band_phrase_from_final_brief(monkeypatch):
    stats = _stats()
    narrative = BriefNarrative(
        summary=(
            "50 relevant postings were found (n=50). Disclosed pay ranges from {salary_p25} "
            "to {salary_p75}, with a salary band of {salary_band} (n=10)."
        ),
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(
                dimension="compensation",
                text="Pay ranges from {salary_p25} to {salary_p75}, with a salary band of {salary_band} (n=10).",
            ),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _FixedNarrativeRunnable(narrative)
    )
    out = write_brief(_brief_state(stats))
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    p25_text = format_money(stats.salary_p25, stats.currency)
    p75_text = format_money(stats.salary_p75, stats.currency)
    comp_insight = next(i for i in brief.insights if i.dimension == "compensation")
    assert p25_text in comp_insight.text and p75_text in comp_insight.text
    # The band phrase was deduped away - its formatted value must not also
    # appear a second time right next to the range it just repeats.
    assert "salary band of" not in comp_insight.text


# ---------------------------------------------------------------------------
# End-to-end via write_brief
# ---------------------------------------------------------------------------


def _brief_state(stats: MarketStats) -> dict:
    return {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR"),
        "postings": [_posting(id=f"p{i}") for i in range(50)],
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
        "skills": [],
        "stats": stats,
    }


class _FixedNarrativeRunnable:
    def __init__(self, narrative: BriefNarrative):
        self._narrative = narrative

    def invoke(self, *a, **kw):
        return self._narrative


def test_write_brief_substitutes_placeholder_with_real_formatted_salary(monkeypatch):
    stats = _stats()
    narrative = BriefNarrative(
        summary="50 relevant postings were found (n=50). Median pay is {salary_median} (n=10).",
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(dimension="compensation", text="Median pay is {salary_median} (n=10)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _FixedNarrativeRunnable(narrative)
    )
    out = write_brief(_brief_state(stats))
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    expected = format_money(stats.salary_median, stats.currency)
    assert expected in brief.summary
    assert "{salary_median}" not in brief.summary
    comp_insight = next(i for i in brief.insights if i.dimension == "compensation")
    assert expected in comp_insight.text
    assert "{salary_median}" not in comp_insight.text


def test_write_brief_falls_back_to_template_when_llm_writes_raw_salary_number(monkeypatch):
    stats = _stats()
    bad_narrative = BriefNarrative(
        summary="50 relevant postings were found (n=50).",
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(dimension="compensation", text="Median pay is 1525000 (n=10)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _FixedNarrativeRunnable(bad_narrative)
    )
    out = write_brief(_brief_state(stats))
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert "LLM narrative failed validation; template brief used." in brief.run_notes.assumptions


def test_write_brief_substitutes_not_enough_data_when_salary_withheld(monkeypatch):
    stats = _stats(salary_n=1, salary_disclosed_pct=2.0, salary_median=None, salary_p25=None, salary_p75=None)
    narrative = BriefNarrative(
        summary="50 relevant postings were found (n=50). Pay band: {salary_band} (n=1).",
        insights=[
            NarrativeInsight(dimension="demand", text="50 relevant postings were found (n=50)."),
            NarrativeInsight(dimension="compensation", text="Pay band: {salary_band} (n=1)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=10)."),
            NarrativeInsight(dimension="demand", text="50 postings underpin this (n=50)."),
        ],
        outlook_level="Competitive",
        outlook_reason="50 relevant postings.",
        recommended_title="Data Analyst",
    )
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _FixedNarrativeRunnable(narrative)
    )
    out = write_brief(_brief_state(stats))
    brief = out["brief"]
    comp_insight = next(i for i in brief.insights if i.dimension == "compensation")
    assert "not enough disclosed salaries" in comp_insight.text
    assert "{salary_band}" not in comp_insight.text
