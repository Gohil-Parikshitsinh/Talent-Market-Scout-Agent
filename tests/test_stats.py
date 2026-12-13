"""Unit + integration tests for analysis module's Phase 3 pipeline:
compute_stats (pure Python) and the Send-based fan_out -> analyse_batch ->
merge_analysis skill pipeline. Fast, mock-mode-only (see conftest.py's
autouse network block + require_mock_mode fixture).
"""

import datetime as dt
import json
from pathlib import Path

from src.scout.nodes.analyse import analyse_batch, fan_out, merge_analysis
from src.scout.nodes.stats import compute_stats
from src.scout import config
from src.scout.state import HiringRequest, Posting

FIXTURES = Path(__file__).parent / "fixtures"


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created=dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        description="SQL and Postgres required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


def _iso(days_ago: float) -> str:
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)).isoformat().replace("+00:00", "Z")


def _base_state(postings, country="in", currency="INR") -> dict:
    return {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country=country, currency=currency),
        "postings": postings,
        "assumptions": [],
    }


# ---------------------------------------------------------------------------
# compute_stats: recency, employers, once-per-posting dedupe.
# ---------------------------------------------------------------------------


def test_compute_stats_dedupes_by_id_even_if_upstream_missed_a_duplicate():
    postings = [_posting(id="dup"), _posting(id="dup"), _posting(id="unique")]
    out = compute_stats(_base_state(postings))
    assert out["stats"].n_relevant == 2


def test_compute_stats_recency_percentages():
    postings = [
        _posting(id="fresh", created=_iso(1)),     # within 7d and 30d
        _posting(id="midage", created=_iso(15)),    # within 30d only
        _posting(id="old", created=_iso(400)),      # neither
        _posting(id="old2", created=_iso(500)),     # neither
    ]
    out = compute_stats(_base_state(postings))
    stats = out["stats"]
    assert stats.n_relevant == 4
    assert stats.pct_last_7d == 25.0
    assert stats.pct_last_30d == 50.0


def test_compute_stats_top_employers_top5_by_count():
    postings = []
    counts = {"A": 5, "B": 4, "C": 3, "D": 2, "E": 1, "F": 1}
    i = 0
    for company, n in counts.items():
        for _ in range(n):
            postings.append(_posting(id=f"p{i}", company=company))
            i += 1
    out = compute_stats(_base_state(postings))
    names = [e.name for e in out["stats"].top_employers]
    assert names[:4] == ["A", "B", "C", "D"]
    assert len(out["stats"].top_employers) == 5


# ---------------------------------------------------------------------------
# compute_stats: salary disclosure rule + the <5-disclosures withholding rule.
# ---------------------------------------------------------------------------


def test_predicted_salary_excluded_from_disclosure_and_median():
    postings = [
        _posting(id=f"d{i}", salary_min=1000000, salary_max=1200000, salary_is_predicted=False)
        for i in range(5)
    ] + [
        _posting(id=f"pred{i}", salary_min=2000000, salary_max=2200000, salary_is_predicted=True)
        for i in range(10)
    ]
    out = compute_stats(_base_state(postings))
    stats = out["stats"]
    assert stats.n_relevant == 15
    assert stats.salary_n == 5  # only the non-predicted ones
    assert stats.salary_disclosed_pct == round(100 * 5 / 15, 1)
    assert stats.salary_median is not None
    # Median should sit near the disclosed (1,000,000-1,200,000) band, nowhere
    # near the excluded "predicted" 2,000,000+ figures.
    assert stats.salary_median < 1500000


def test_salary_fields_withheld_below_min_disclosures():
    postings = [
        _posting(id=f"d{i}", salary_min=1000000, salary_max=1200000, salary_is_predicted=False)
        for i in range(config.SALARY_MIN_DISCLOSURES - 1)
    ] + [_posting(id="nosal", salary_min=None, salary_max=None)]
    out = compute_stats(_base_state(postings))
    stats = out["stats"]
    assert stats.salary_n == config.SALARY_MIN_DISCLOSURES - 1
    assert stats.salary_median is None
    assert stats.salary_p25 is None
    assert stats.salary_p75 is None
    assert stats.currency is None
    assert any("withheld" in a for a in out["assumptions"])


def test_salary_fields_reported_at_min_disclosures():
    postings = [
        _posting(id=f"d{i}", salary_min=1000000, salary_max=1200000, salary_is_predicted=False)
        for i in range(config.SALARY_MIN_DISCLOSURES)
    ]
    out = compute_stats(_base_state(postings))
    stats = out["stats"]
    assert stats.salary_n == config.SALARY_MIN_DISCLOSURES
    assert stats.salary_median is not None
    assert stats.currency == "INR"
    assert stats.period == "annual"


def test_no_postings_does_not_crash():
    out = compute_stats(_base_state([]))
    stats = out["stats"]
    assert stats.n_relevant == 0
    assert stats.pct_last_7d == 0.0
    assert stats.salary_n == 0
    assert stats.salary_median is None


# ---------------------------------------------------------------------------
# fan_out / analyse_batch / merge_analysis: batching + once-per-posting skill
# counting + alias merge, against the 250-posting fixture.
# ---------------------------------------------------------------------------


def _load_fixture_postings() -> list[Posting]:
    raw = json.loads((FIXTURES / "postings.json").read_text(encoding="utf-8"))
    return [Posting(**d) for d in raw]


def test_fan_out_batches_do_not_exceed_batch_size():
    postings = _load_fixture_postings()
    state = _base_state(postings)
    sends = fan_out(state)
    assert len(sends) > 1, "250 postings at BATCH_SIZE=40 must produce multiple Send() calls, not one giant call"
    for send in sends:
        assert len(send.arg["batch"]) <= config.BATCH_SIZE
    total_sent = sum(len(send.arg["batch"]) for send in sends)
    assert total_sent == len(postings)


def test_fan_out_exact_batch_count_for_200plus_postings():
    """docs/DESIGN.md §2's ">200 postings" edge case, pinned to an exact number
    (not just "more than one", the looser check above). The raw fixture has
    265 records (250 unique after dedup, 15 duplicate ids) — fan_out itself
    doesn't dedupe (that's collect_and_dedupe/compute_stats's job), so at
    BATCH_SIZE=100 it must dispatch exactly ceil(265/100) == 3 Send()s."""
    import math

    postings = _load_fixture_postings()
    assert len(postings) > 200
    sends = fan_out(_base_state(postings))
    expected_batches = math.ceil(len(postings) / config.BATCH_SIZE)
    assert expected_batches == 3
    assert len(sends) == expected_batches
    sizes = [len(send.arg["batch"]) for send in sends]
    assert sizes[:-1] == [config.BATCH_SIZE] * (len(sizes) - 1), "every batch but the last must be full-sized"
    assert sizes[-1] == len(postings) - config.BATCH_SIZE * (expected_batches - 1)
    assert sum(sizes) == len(postings)


def test_fan_out_empty_postings_still_dispatches_one_batch():
    """Zero postings must not dead-end the graph before merge_analysis runs
    (an empty `[]` from a conditional-edge Send router stops that branch
    entirely) — fan_out sends exactly one empty batch instead."""
    sends = fan_out(_base_state([]))
    assert len(sends) == 1
    assert sends[0].arg["batch"] == []


def test_analyse_batch_empty_batch_never_crashes():
    out = analyse_batch({"batch": [], "role": "Data Analyst"})
    batch = out["batch_results"][0]
    assert batch.items == []
    assert batch.note


def test_full_fixture_pipeline_produces_stats_and_top15_skills():
    """Integration smoke test (docs/DESIGN.md Phase 3 'done when'): the full
    250-posting fixture must flow through compute_stats -> fan_out ->
    analyse_batch (xN, mocked) -> merge_analysis with no exceptions, multiple
    batches, and a sensible top-15 skill list."""
    postings = _load_fixture_postings()
    state = _base_state(postings)

    stats_out = compute_stats(state)
    state.update(stats_out)
    assert state["stats"].n_relevant == 250  # 265 raw incl. 15 duplicate ids -> 250 unique

    sends = fan_out(state)
    assert len(sends) >= 2  # confirms real batching, not one giant call
    batch_results = [analyse_batch(send.arg)["batch_results"][0] for send in sends]
    state["batch_results"] = batch_results

    merged = merge_analysis(state)
    skills = merged["skills"]
    assert 0 < len(skills) <= 15
    # Sorted descending by n_postings.
    assert all(a.n_postings >= b.n_postings for a, b in zip(skills, skills[1:]))
    # No skill can be mentioned by more postings than exist in the market.
    assert all(s.n_postings <= state["stats"].n_relevant for s in skills)
    # Known alias pairs seeded into the fixture's descriptions must have
    # merged into one canonical name each, not split into duplicate rows.
    names = {s.name for s in skills}
    assert "PostgreSQL" in names
    assert "Power BI" in names or "JavaScript" in names


def test_merge_analysis_counts_each_skill_once_per_posting():
    """A skill mentioned twice in one posting's raw skill list must still
    only count once towards that skill's n_postings."""
    from src.scout.state import PostingSkills, SkillBatch

    batch = SkillBatch(items=[
        PostingSkills(posting_id="p1", skills=["Postgres", "PostgreSQL", "postgres"]),  # same skill x3
        PostingSkills(posting_id="p2", skills=["JavaScript"]),
    ])
    state = {"batch_results": [batch], "postings": [], "stats": None, "assumptions": []}
    merged = merge_analysis(state)
    by_name = {s.name: s.n_postings for s in merged["skills"]}
    assert by_name["PostgreSQL"] == 1
    assert by_name["JavaScript"] == 1


def test_merge_analysis_surfaces_batch_failure_notes_as_assumptions():
    from src.scout.state import SkillBatch

    batch = SkillBatch(items=[], note="LLM call failed for a batch of 3 posting(s)")
    state = {"batch_results": [batch], "postings": [], "stats": None, "assumptions": []}
    merged = merge_analysis(state)
    assert any("LLM call failed" in a for a in merged["assumptions"])
