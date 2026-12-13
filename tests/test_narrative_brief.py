"""Coverage for the "LLM writes narrative only" fix:

- write_brief asks the LLM for the small `BriefNarrative` schema (not the
  full `MarketBrief`), and assembles the rest (confidence, n_postings,
  salary_band, top_skills, run_notes, generated_at) in code,
- a validation failure is logged quietly (one warning line, no traceback)
  and retried once, then falls back to the template with the exact run note
  "LLM narrative failed validation; template brief used.",
- the live Gemini model is created with max_output_tokens=2048 so a
  degenerate/runaway generation can't run forever.
"""

from src.scout import llm as llm_module
from src.scout.nodes.brief import write_brief
from src.scout.nodes.stats import compute_stats
from src.scout.schemas import BriefNarrative, MarketBrief, NarrativeInsight
from src.scout.state import HiringRequest, Posting


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=1_000_000, salary_max=1_200_000, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


def _brief_state() -> dict:
    postings = [_posting(id=f"p{i}") for i in range(40)]
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR"),
        "postings": postings,
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
        "skills": [],
    }
    state.update(compute_stats(state))
    return state


class _FixedNarrativeRunnable:
    """Always returns the same (bad) narrative, so validation fails on both
    the first attempt and the one allowed retry."""

    def __init__(self, narrative: BriefNarrative):
        self._narrative = narrative

    def invoke(self, *a, **kw):
        return self._narrative


def _bad_narrative() -> BriefNarrative:
    return BriefNarrative(
        summary="A made up summary with an invented number 987654321.",
        insights=[
            NarrativeInsight(dimension="demand", text="987654321 relevant postings were found (n=987654321)."),
            NarrativeInsight(dimension="compensation", text="Pay is great (n=1)."),
            NarrativeInsight(dimension="skills", text="SQL everywhere (n=1)."),
            NarrativeInsight(dimension="demand", text="Still 987654321 postings (n=987654321)."),
        ],
        outlook_level="Favourable",
        outlook_reason="n_relevant is high.",
        recommended_title="Data Analyst",
    )


def test_write_brief_falls_back_to_template_with_exact_run_note_on_validation_failure(monkeypatch):
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _FixedNarrativeRunnable(_bad_narrative())
    )
    state = _brief_state()
    out = write_brief(state)
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert "LLM narrative failed validation; template brief used." in brief.run_notes.assumptions


def test_structured_call_exception_is_logged_without_traceback(monkeypatch, caplog):
    class _RaisingRunnable:
        def invoke(self, *a, **kw):
            raise RuntimeError("simulated degenerate/runaway generation")

    monkeypatch.setattr("src.scout.nodes.brief.structured", lambda model_cls: _RaisingRunnable())
    import logging

    with caplog.at_level(logging.WARNING, logger="src.scout.nodes.brief"):
        state = _brief_state()
        out = write_brief(state)
    assert isinstance(out["brief"], MarketBrief)
    assert "Traceback" not in caplog.text
    assert any("structured call failed" in r.message for r in caplog.records)


def test_write_brief_succeeds_with_valid_narrative_and_assembles_full_brief():
    """A well-formed BriefNarrative (via the mock) must still produce a
    complete MarketBrief with code-computed confidence/n_postings/salary
    band/top_skills, not just narrative fields."""
    state = _brief_state()
    out = write_brief(state)
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert brief.recommendations.salary_band != ""
    for insight in brief.insights:
        assert insight.confidence in ("High", "Medium", "Low")
        assert insight.n_postings >= 0


def test_live_mode_caps_max_output_tokens(monkeypatch):
    captured: dict = {}

    class _FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", _FakeChatModel)
    monkeypatch.setattr(llm_module.config, "SCOUT_MODE", "live")
    llm_module._mock_singleton = None
    llm_module.get_llm()
    assert captured.get("max_output_tokens") == 2048


def test_live_mode_never_retries_within_one_model(monkeypatch):
    """max_retries=0: a 429/503 must move straight to the next model in the
    fallback chain, not retry the same (already rate-limited) model 3x."""
    captured: dict = {}

    class _FakeChatModel:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", _FakeChatModel)
    monkeypatch.setattr(llm_module.config, "SCOUT_MODE", "live")
    llm_module.get_llm()
    assert captured.get("max_retries") == 0
