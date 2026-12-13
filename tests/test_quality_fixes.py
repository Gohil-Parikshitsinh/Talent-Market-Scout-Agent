"""Coverage for the live-testing quality fixes:

- outlook decided only from demand signals + pay spread (salary_disclosed_pct
  must never decide it, only lower compensation confidence elsewhere),
- format_money's INR-LPA / symbol+comma forms, and the number validator
  accepting them,
- analyse_batch's deterministic keyword pass merged with the LLM's own
  extraction (never silently empty on an LLM failure), and merge_analysis
  surfacing failed batches in both assumptions and api_errors,
- compute_stats recording how many salaries were excluded as predicted,
- test-mode isolation (SCOUT_MODE forced to mock regardless of .env).
"""

from src.scout import config as scout_config
from src.scout.nodes.analyse import analyse_batch, merge_analysis
from src.scout.nodes.brief import _template_outlook
from src.scout.nodes.stats import compute_stats
from src.scout.render import format_money
from src.scout.state import HiringRequest, Posting, SkillBatch


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


def _base_state(postings, country="in", currency="INR") -> dict:
    return {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country=country, currency=currency),
        "postings": postings,
        "assumptions": [],
    }


# ---------------------------------------------------------------------------
# Outlook rubric: demand + pay spread only, never salary_disclosed_pct.
# ---------------------------------------------------------------------------


def _signals(**overrides) -> dict:
    base = dict(
        n_relevant=50, pct_last_7d=20.0, employer_concentration_pct=30.0,
        salary_n=0, salary_spread_ratio=None, salary_disclosed_pct=2.0,
    )
    base.update(overrides)
    return base


def test_low_salary_disclosure_alone_never_triggers_hard_to_fill():
    """Strong demand signals + almost no salary disclosure (2%) must still be
    Favourable - disclosure share must never decide the outlook."""
    outlook = _template_outlook(_signals(salary_disclosed_pct=2.0))
    assert outlook.level == "Favourable"


def test_wide_salary_spread_with_enough_disclosures_triggers_hard_to_fill():
    """Otherwise-Favourable demand signals, but salary_n >= 5 and a wildly
    inconsistent pay spread, must flip the outlook to Hard to fill."""
    outlook = _template_outlook(_signals(salary_n=10, salary_spread_ratio=3.0))
    assert outlook.level == "Hard to fill"
    assert "3.0" in outlook.reason or "spread" in outlook.reason.lower()


def test_wide_spread_ignored_below_salary_n_five():
    """The same wide ratio must NOT affect the outlook when too few postings
    disclosed pay to trust it (salary_n < 5)."""
    outlook = _template_outlook(_signals(salary_n=3, salary_spread_ratio=5.0))
    assert outlook.level == "Favourable"


def test_low_volume_is_hard_to_fill_regardless_of_spread():
    outlook = _template_outlook(_signals(n_relevant=5, salary_n=10, salary_spread_ratio=1.0))
    assert outlook.level == "Hard to fill"


def test_high_employer_concentration_is_hard_to_fill():
    outlook = _template_outlook(_signals(employer_concentration_pct=80.0))
    assert outlook.level == "Hard to fill"


def test_middling_signals_are_competitive():
    outlook = _template_outlook(_signals(n_relevant=20, pct_last_7d=5.0))
    assert outlook.level == "Competitive"


# ---------------------------------------------------------------------------
# format_money
# ---------------------------------------------------------------------------


def test_format_money_inr_shows_lpa():
    assert format_money(1_525_000, "INR") == "₹15.25 LPA"


def test_format_money_usd_shows_dollar_comma_no_decimals():
    assert format_money(85_000, "USD") == "$85,000"


def test_format_money_gbp_uses_pound_symbol():
    assert format_money(85_000, "GBP") == "£85,000"


def test_format_money_unknown_currency_falls_back_to_code():
    assert format_money(85_000, "JPY") == "JPY 85,000"


# ---------------------------------------------------------------------------
# analyse_batch: deterministic keyword pass merged with the LLM, never empty
# on a failure, and merge_analysis surfaces failures in api_errors too.
# ---------------------------------------------------------------------------


def test_analyse_batch_finds_keyword_skills_even_if_llm_unavailable(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.analyse.structured", lambda model_cls: None)
    batch = [{"id": "p1", "title": "Data Analyst", "description": "Needs SQL and Excel, Power BI a plus."}]
    out = analyse_batch({"batch": batch, "role": "Data Analyst"})
    result = out["batch_results"][0]
    assert result.note and "keyword-only" in result.note
    skills_found = {s for item in result.items for s in item.skills}
    assert any("sql" in s.lower() for s in skills_found)
    assert any("excel" in s.lower() for s in skills_found)


def test_merge_analysis_records_failed_batch_in_api_errors_and_assumptions():
    batch = SkillBatch(items=[], note="LLM call failed for a batch of 3 posting(s)")
    state = {"batch_results": [batch], "postings": [], "stats": None, "assumptions": [], "api_errors": []}
    merged = merge_analysis(state)
    assert any("LLM call failed" in e for e in merged["api_errors"])
    assert any("LLM call failed" in a for a in merged["assumptions"])


def test_merge_analysis_always_notes_truncated_descriptions():
    batch = SkillBatch(items=[], note=None)
    state = {"batch_results": [batch], "postings": [], "stats": None, "assumptions": []}
    merged = merge_analysis(state)
    assert any("truncated" in a.lower() for a in merged["assumptions"])


# ---------------------------------------------------------------------------
# compute_stats: predicted-salary exclusion assumption
# ---------------------------------------------------------------------------


def test_compute_stats_notes_how_many_salaries_excluded_as_predicted():
    postings = (
        [_posting(id=f"d{i}", salary_min=1_000_000, salary_max=1_200_000, salary_is_predicted=False) for i in range(5)]
        + [_posting(id=f"pred{i}", salary_min=2_000_000, salary_max=2_200_000, salary_is_predicted=True) for i in range(3)]
    )
    out = compute_stats(_base_state(postings))
    assert any("3" in a and "predicted" in a.lower() for a in out["assumptions"])


# ---------------------------------------------------------------------------
# Test-mode isolation
# ---------------------------------------------------------------------------


def test_scout_mode_is_forced_to_mock_for_every_test():
    assert scout_config.SCOUT_MODE == "mock"
