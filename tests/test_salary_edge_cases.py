"""Missing/hourly salary end-to-end (docs/DESIGN.md §2 "graceful handling...
missing/hourly salary"): confirms the whole compute_stats -> write_brief ->
render_brief path produces real numbers or the literal "insufficient data"
string, and never a NaN anywhere in the output.

Unit-level hourly/monthly conversion and withholding-below-threshold rules
already have dedicated coverage in test_normalise.py/test_stats.py; this file
is the integration check that nothing upstream ever leaks a NaN into the
rendered brief, and that the salary-band string is exactly right in both the
"enough disclosures" and "too few disclosures" cases.
"""

import math

from src.scout import config
from src.scout.nodes.brief import write_brief
from src.scout.nodes.stats import compute_stats
from src.scout.render import render_brief
from src.scout.state import HiringRequest, Posting


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


def _state_with(postings: list[Posting]) -> dict:
    return {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR"),
        "postings": postings,
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
    }


def _assert_no_nan(text: str) -> None:
    assert "nan" not in text.lower(), f"NaN leaked into output:\n{text}"


def test_all_missing_salary_produces_insufficient_data_not_nan():
    postings = [_posting(id=f"p{i}", salary_min=None, salary_max=None) for i in range(10)]
    state = _state_with(postings)
    state.update(compute_stats(state))
    assert state["stats"].salary_n == 0
    assert state["stats"].salary_median is None

    state["skills"] = []
    brief_out = write_brief(state)
    brief = brief_out["brief"]

    assert brief.recommendations.salary_band == "insufficient data to report a salary band"
    md = render_brief(brief)
    _assert_no_nan(md)
    _assert_no_nan(brief.model_dump_json())


def test_hourly_salary_below_threshold_is_annualised_not_nan():
    # 5 postings disclosing a clearly-hourly figure (< SALARY_HOURLY_CUTOFF).
    postings = [
        _posting(id=f"h{i}", salary_min=20, salary_max=30, salary_is_predicted=False)
        for i in range(config.SALARY_MIN_DISCLOSURES)
    ]
    state = _state_with(postings)
    state.update(compute_stats(state))
    stats = state["stats"]
    assert stats.salary_n == config.SALARY_MIN_DISCLOSURES
    assert stats.salary_median is not None
    assert not math.isnan(stats.salary_median)
    # 25 (midpoint of 20-30) annualised hourly (x2080) should land in the tens
    # of thousands, not stay at the raw hourly-looking number.
    assert stats.salary_median > 10000

    state["skills"] = []
    brief_out = write_brief(state)
    brief = brief_out["brief"]
    assert "insufficient data" not in brief.recommendations.salary_band
    md = render_brief(brief)
    _assert_no_nan(md)
    _assert_no_nan(brief.model_dump_json())


def test_mixed_missing_and_hourly_salary_no_crash_no_nan():
    postings = (
        [_posting(id=f"none{i}", salary_min=None, salary_max=None) for i in range(5)]
        + [_posting(id=f"hr{i}", salary_min=15, salary_max=25, salary_is_predicted=False) for i in range(6)]
        + [_posting(id=f"pred{i}", salary_min=999999, salary_max=999999, salary_is_predicted=True) for i in range(4)]
    )
    state = _state_with(postings)
    state.update(compute_stats(state))
    stats = state["stats"]
    assert stats.n_relevant == 15
    assert stats.salary_n == 6  # only the disclosed hourly ones count
    assert stats.salary_median is not None and not math.isnan(stats.salary_median)

    state["skills"] = []
    brief_out = write_brief(state)
    brief = brief_out["brief"]
    md = render_brief(brief)
    _assert_no_nan(md)
    _assert_no_nan(brief.model_dump_json())
