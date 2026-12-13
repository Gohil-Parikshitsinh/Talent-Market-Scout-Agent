"""Unit tests for analysis module's salary + skill normalisation functions
(src/scout/normalise.py). Fast, pure-Python, no LLM/network involved — these
exercise exactly the heuristics docs/DESIGN.md §3 fixes (hourly/monthly/annual
breakpoints, predicted-salary exclusion, IQR outlier drop, alias merge).
"""

from src.scout import config
from src.scout.normalise import (
    annualise_salary,
    canonical_skill,
    compute_salary_series,
    currency_for,
    disclosed_salary_point,
    drop_iqr_outliers,
    is_salary_disclosed,
    percentile,
)
from src.scout.state import Posting


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL and Postgres required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


# ---------------------------------------------------------------------------
# Disclosure rule: predicted salary never counts, even with min/max present.
# ---------------------------------------------------------------------------


def test_disclosed_requires_non_predicted_and_some_value():
    assert is_salary_disclosed(_posting(salary_min=1000, salary_max=2000, salary_is_predicted=False))
    assert not is_salary_disclosed(_posting(salary_min=1000, salary_max=2000, salary_is_predicted=True))
    assert not is_salary_disclosed(_posting(salary_min=None, salary_max=None, salary_is_predicted=False))


def test_predicted_salary_as_int_one_also_excluded():
    """Posting.salary_is_predicted is typed bool, but pydantic lax-mode
    coerces a raw `1` the same as `True` (docs/DESIGN.md §11: source data may use
    either 0/1 or true/false) — confirm the exclusion rule holds either way."""
    assert not is_salary_disclosed(_posting(salary_min=1000, salary_max=2000, salary_is_predicted=1))
    assert is_salary_disclosed(_posting(salary_min=1000, salary_max=2000, salary_is_predicted=0))


def test_disclosed_point_is_midpoint_or_the_single_bound():
    assert disclosed_salary_point(_posting(salary_min=1000, salary_max=2000)) == 1500
    assert disclosed_salary_point(_posting(salary_min=1000, salary_max=None)) == 1000
    assert disclosed_salary_point(_posting(salary_min=None, salary_max=2000)) == 2000
    assert disclosed_salary_point(_posting(salary_min=None, salary_max=None)) is None


# ---------------------------------------------------------------------------
# Period detection breakpoints (docs/DESIGN.md §3 / config.py).
# ---------------------------------------------------------------------------


def test_value_under_hourly_cutoff_is_annualised_x2080():
    value, period = annualise_salary(40, "USD")
    assert period == "hourly"
    assert value == 40 * 2080


def test_mid_range_non_inr_is_treated_as_monthly_x12():
    value, period = annualise_salary(6000, "USD")
    assert period == "monthly"
    assert value == 6000 * 12


def test_mid_range_inr_is_NOT_treated_as_monthly():
    """The INR carve-out: Indian annual salaries are commonly quoted in this
    same numeric band (lakhs/year), so INR must skip the monthly multiplier
    that a USD figure of the same magnitude would get."""
    value, period = annualise_salary(6000, "INR")  # same raw value as the USD monthly test above
    assert period == "annual"
    assert value == 6000  # unchanged, no x12 applied


def test_value_at_or_above_monthly_cutoff_is_already_annual():
    value, period = annualise_salary(config.SALARY_MONTHLY_CUTOFF, "USD")
    assert period == "annual"
    assert value == config.SALARY_MONTHLY_CUTOFF


def test_breakpoints_are_read_from_config_not_hardcoded():
    # Exactly at the hourly cutoff should NOT be classified hourly (< not <=).
    value, period = annualise_salary(config.SALARY_HOURLY_CUTOFF, "USD")
    assert period in ("monthly", "annual")
    assert value != config.SALARY_HOURLY_CUTOFF * 2080


# ---------------------------------------------------------------------------
# IQR outlier dropping.
# ---------------------------------------------------------------------------


def test_percentile_linear_interpolation():
    values = [10, 20, 30, 40]
    assert percentile(values, 50) == 25
    assert percentile(values, 0) == 10
    assert percentile(values, 100) == 40


def test_drop_iqr_outliers_removes_far_values_keeps_the_rest():
    values = [100, 102, 98, 101, 99, 100, 100000]  # one wild outlier
    kept, n_dropped = drop_iqr_outliers(values)
    assert n_dropped == 1
    assert 100000 not in kept
    assert len(kept) == len(values) - 1


def test_drop_iqr_outliers_noop_below_four_points():
    values = [1, 2, 3]
    kept, n_dropped = drop_iqr_outliers(values)
    assert kept == values
    assert n_dropped == 0


# ---------------------------------------------------------------------------
# compute_salary_series: end-to-end (disclosure -> annualise -> IQR) + notes.
# ---------------------------------------------------------------------------


def test_compute_salary_series_excludes_predicted_and_logs_conversions():
    postings = [
        _posting(id="a", salary_min=40, salary_max=50, salary_is_predicted=False),       # hourly
        _posting(id="b", salary_min=5000, salary_max=6000, salary_is_predicted=False),   # monthly (USD)
        _posting(id="c", salary_min=90000, salary_max=110000, salary_is_predicted=False),  # annual
        _posting(id="d", salary_min=90000, salary_max=110000, salary_is_predicted=True),   # excluded (predicted)
        _posting(id="e", salary_min=None, salary_max=None, salary_is_predicted=False),     # excluded (no value)
    ]
    values, notes = compute_salary_series(postings, "USD")
    assert len(values) == 3  # d and e excluded
    assert any("hourly" in n for n in notes)
    assert any("monthly" in n for n in notes)


def test_compute_salary_series_inr_currency_skips_monthly_band():
    postings = [_posting(id=f"p{i}", salary_min=6000, salary_max=6000, salary_is_predicted=False) for i in range(5)]
    values, notes = compute_salary_series(postings, "INR")
    assert values == [6000] * 5
    assert not any("monthly" in n for n in notes)


# ---------------------------------------------------------------------------
# currency_for
# ---------------------------------------------------------------------------


def test_currency_for_known_and_unknown_country():
    assert currency_for("in") == "INR"
    assert currency_for("us") == "USD"
    assert currency_for(None) == "USD"
    assert currency_for("zz") == "USD"


# ---------------------------------------------------------------------------
# Skill alias merge.
# ---------------------------------------------------------------------------


def test_canonical_skill_merges_known_variants():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL") == "PostgreSQL"
    assert canonical_skill("js") == canonical_skill("JavaScript") == "JavaScript"
    assert canonical_skill("Power BI") == canonical_skill("PowerBI") == "Power BI"
    assert canonical_skill("  POSTGRES  ") == "PostgreSQL"


def test_canonical_skill_unmapped_still_normalises_deterministically():
    assert canonical_skill("some new tool") == canonical_skill("Some New Tool")


def test_canonical_skill_empty_string():
    assert canonical_skill("   ") == ""
