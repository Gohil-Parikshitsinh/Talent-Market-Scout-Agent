"""Malformed/unavailable LLM output (docs/DESIGN.md §2 "graceful handling...")
and the agent-file's "fake LLM returning None/garbage -> retry -> fallback,
no crash" edge case.

Rather than make the deterministic `MockChatModel` itself misbehave, these
tests monkeypatch each node's imported `structured` name directly (every
node does `from ..llm import structured` and calls `structured(SomeModel)`,
per `llm.py`'s own documented "or bypass this entirely and monkeypatch
`get_llm`/`structured` directly in their own unit tests" escape hatch) to
simulate the three ways a structured-output call can go wrong:
  1. `structured(Model)` itself returns None (couldn't even build the runnable).
  2. The returned runnable's `.invoke(...)` raises.
  3. The returned runnable's `.invoke(...)` returns the wrong type entirely.

Every one of these must degrade to a sensible code-side default/fallback,
never raise out of the node (docs/DESIGN.md §7).
"""

from src.scout.nodes.brief import write_brief
from src.scout.nodes.clarify import assess_clarity
from src.scout.nodes.intake import intake
from src.scout.nodes.plan import plan_search
from src.scout.schemas import MarketBrief
from src.scout.state import HiringRequest


class _RaisingRunnable:
    def invoke(self, *a, **kw):
        raise RuntimeError("simulated malformed/broken LLM call")


class _WrongTypeRunnable:
    def __init__(self, value=None):
        self._value = value

    def invoke(self, *a, **kw):
        return self._value


def _request(**overrides) -> HiringRequest:
    base = dict(role="Data Analyst", location="Bangalore", country="in", currency="INR")
    base.update(overrides)
    return HiringRequest(**base)


# ---------------------------------------------------------------------------
# assess_clarity
# ---------------------------------------------------------------------------


def test_assess_clarity_falls_back_open_when_structured_unavailable(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.clarify.structured", lambda model_cls: None)
    state = {"request": _request()}
    out = assess_clarity(state)
    assert out["clarity"].is_clear is True  # fail open, never blocks the user on a plumbing failure


def test_assess_clarity_falls_back_open_when_invoke_raises(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.clarify.structured", lambda model_cls: _RaisingRunnable())
    state = {"request": _request()}
    out = assess_clarity(state)
    assert out["clarity"].is_clear is True
    assert out["clarity"].questions == []


# ---------------------------------------------------------------------------
# intake / plan_search: same "structured unavailable -> deterministic
# fallback, never raise" contract, for completeness alongside assess_clarity.
# ---------------------------------------------------------------------------


def test_intake_falls_back_to_comma_split_when_structured_unavailable(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.intake.structured", lambda model_cls: None)
    out = intake({"raw_input": "Data Analyst, Bangalore"})
    assert out["request"].role == "Data Analyst"
    assert out["request"].location == "Bangalore"


def test_plan_search_falls_back_to_single_variant_when_invoke_raises(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.plan.structured", lambda model_cls: _RaisingRunnable())
    state = {"request": _request()}
    out = plan_search(state)
    assert out["plan"].title_variants == ["Data Analyst"]
    assert out["plan"].country == "in"


# ---------------------------------------------------------------------------
# write_brief: None / raising / wrong-type structured output must all
# degrade to the deterministic template brief (never crash, never produce an
# incomplete MarketBrief), and must say so in run_notes.assumptions.
# ---------------------------------------------------------------------------


def _brief_state() -> dict:
    return {
        "request": _request(),
        "stats": None,
        "skills": [],
        "qa_log": [],
        "postings": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
    }


def test_write_brief_falls_back_to_template_when_structured_unavailable(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.brief.structured", lambda model_cls: None)
    out = write_brief(_brief_state())
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert 4 <= len(brief.insights) <= 7
    assert any("template brief" in a for a in brief.run_notes.assumptions)


def test_write_brief_falls_back_to_template_when_invoke_raises(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.brief.structured", lambda model_cls: _RaisingRunnable())
    out = write_brief(_brief_state())
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert 4 <= len(brief.insights) <= 7
    assert any("template brief" in a for a in brief.run_notes.assumptions)


def test_write_brief_falls_back_to_template_when_wrong_type_returned(monkeypatch):
    """The structured runnable itself "succeeding" but returning garbage (not
    even a MarketBrief instance) must be treated the same as a hard failure."""
    monkeypatch.setattr(
        "src.scout.nodes.brief.structured", lambda model_cls: _WrongTypeRunnable({"not": "a brief"})
    )
    out = write_brief(_brief_state())
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert 4 <= len(brief.insights) <= 7


def test_write_brief_never_crashes_on_none_result():
    """A structured call that returns None outright (garbage/empty output)
    must not propagate - still produces a complete, valid MarketBrief."""
    import src.scout.nodes.brief as brief_mod

    class _NoneRunnable:
        def invoke(self, *a, **kw):
            return None

    original = brief_mod.structured
    brief_mod.structured = lambda model_cls: _NoneRunnable()
    try:
        out = write_brief(_brief_state())
    finally:
        brief_mod.structured = original
    brief = out["brief"]
    assert isinstance(brief, MarketBrief)
    assert 4 <= len(brief.insights) <= 7
