"""Coverage for the Streamlit-reported "Engineer, Texas" clarify-merge bugs:

- role refinement combines a bare discipline answer ("Software") with the
  original role word ("Engineer") instead of discarding it, and normalises
  an already-role-mentioning answer ("Civil engineering") rather than
  duplicating it,
- a combined location answer ("Austin, USA"/"Austin, TX") is split into a
  clean `location` ("Austin") and `country` ("us") - the country/state name
  never ends up inside Adzuna's `where` string,
- no filler/duplicate insights, and fewer than 4 is fine on thin data,
- a low-data outlook (n_relevant < 10) says so plainly, in both
  `outlook.reason` and `summary`.
"""

import uuid

from langgraph.types import Command

from src.scout.graph import build_graph
from src.scout.nodes.brief import _dedupe_by_text, _low_data_caveat, _template_brief, _template_outlook
from src.scout.nodes.clarify import _refine_role, _split_location_country
from src.scout.schemas import Insight, RunNotes
from src.scout.state import MarketStats


# ---------------------------------------------------------------------------
# _refine_role
# ---------------------------------------------------------------------------


def test_refine_role_appends_when_answer_omits_the_role_word():
    assert _refine_role("Engineer", "Software") == "Software Engineer"


def test_refine_role_normalises_a_word_already_containing_the_role():
    assert _refine_role("Engineer", "Civil engineering") == "Civil Engineer"


def test_refine_role_leaves_a_full_title_answer_unchanged():
    assert _refine_role("Engineer", "Mechanical Engineer") == "Mechanical Engineer"


# ---------------------------------------------------------------------------
# _split_location_country
# ---------------------------------------------------------------------------


def test_split_location_country_handles_country_name():
    assert _split_location_country("Austin, USA") == ("Austin", "us")


def test_split_location_country_handles_us_state_abbreviation():
    assert _split_location_country("Austin, TX") == ("Austin", "us")


def test_split_location_country_handles_us_state_full_name():
    assert _split_location_country("Austin, Texas") == ("Austin", "us")


def test_split_location_country_leaves_unrecognised_trailing_segment_alone():
    location, country = _split_location_country("Austin, Travis County")
    assert location == "Austin, Travis County"
    assert country is None


def test_split_location_country_no_comma_returns_as_is():
    assert _split_location_country("Bangalore") == ("Bangalore", None)


# ---------------------------------------------------------------------------
# No filler insights
# ---------------------------------------------------------------------------


def test_dedupe_by_text_drops_exact_duplicates_keeps_first():
    a = Insight(dimension="demand", text="same text (n=5).", confidence="Low", n_postings=5)
    b = Insight(dimension="skills", text="same text (n=5).", confidence="Low", n_postings=5)
    c = Insight(dimension="demand", text="different text (n=5).", confidence="Low", n_postings=5)
    deduped = _dedupe_by_text([a, b, c])
    assert deduped == [a, c]


def test_template_brief_allows_fewer_than_four_insights_on_thin_data():
    stats = MarketStats(
        n_relevant=3, pct_last_7d=0.0, pct_last_30d=0.0, top_employers=[],
        salary_n=0, salary_disclosed_pct=0.0, salary_median=None, salary_p25=None,
        salary_p75=None, currency=None, period="annual",
    )
    signals = {
        "n_relevant": 3, "pct_last_7d": 0.0, "employer_concentration_pct": 0.0,
        "salary_n": 0, "salary_spread_ratio": None, "salary_disclosed_pct": 0.0,
    }
    run_notes = RunNotes(questions_asked=[], postings_analysed=3, fetch_attempts=0)
    brief = _template_brief("Welding Inspector", "Loveland, Colorado", stats, [], signals, run_notes)
    assert 1 <= len(brief.insights) < 4
    assert len({i.text for i in brief.insights}) == len(brief.insights), "no duplicate insight text"


# ---------------------------------------------------------------------------
# Low-data outlook, visible in both outlook.reason and summary
# ---------------------------------------------------------------------------


def test_template_outlook_is_directional_only_below_ten_postings():
    signals = {
        "n_relevant": 3, "pct_last_7d": 0.0, "employer_concentration_pct": 0.0,
        "salary_n": 0, "salary_spread_ratio": None, "salary_disclosed_pct": 0.0,
    }
    outlook = _template_outlook(signals)
    assert outlook.level in ("Favourable", "Competitive", "Hard to fill")
    assert outlook.reason == _low_data_caveat(3)
    assert "Directional only" in outlook.reason
    assert "3" in outlook.reason


def test_template_brief_summary_mentions_low_data_caveat():
    stats = MarketStats(
        n_relevant=3, pct_last_7d=0.0, pct_last_30d=0.0, top_employers=[],
        salary_n=0, salary_disclosed_pct=0.0, salary_median=None, salary_p25=None,
        salary_p75=None, currency=None, period="annual",
    )
    signals = {
        "n_relevant": 3, "pct_last_7d": 0.0, "employer_concentration_pct": 0.0,
        "salary_n": 0, "salary_spread_ratio": None, "salary_disclosed_pct": 0.0,
    }
    run_notes = RunNotes(questions_asked=[], postings_analysed=3, fetch_attempts=0)
    brief = _template_brief("Welding Inspector", "Loveland, Colorado", stats, [], signals, run_notes)
    assert "Directional only" in brief.summary
    assert "too few to judge reliably" in brief.summary


# ---------------------------------------------------------------------------
# End-to-end: "Engineer, Texas" -> "Software" / "Austin, USA"
# ---------------------------------------------------------------------------


def test_engineer_texas_clarify_then_austin_usa_produces_clean_request_and_brief():
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}

    paused = graph.invoke({"raw_input": "Engineer, Texas"}, cfg)
    assert "__interrupt__" in paused
    questions = paused["__interrupt__"][0].value["questions"]

    answers = {}
    for q in questions:
        q_low = q.lower()
        if "role" in q_low or "discipline" in q_low or "title" in q_low:
            answers[q] = "Software"
        else:
            answers[q] = "Austin, USA"

    result = graph.invoke(Command(resume=answers), cfg)
    assert "__interrupt__" not in result

    request = result["request"]
    assert request.role == "Software Engineer"
    assert request.location == "Austin"
    assert request.country == "us"

    assert result["brief"] is not None
    assert len(result["brief"].insights) >= 1
