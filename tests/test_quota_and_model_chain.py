"""Coverage for the quota-efficiency/resilience pass:

- `structured()`/`bind_tools_with_fallback()` chain every model in
  `config.LLM_MODELS` with `.with_fallbacks()`: a failure on one model moves
  to the next, and the chain raises `QuotaExhaustedError` only if every
  model hits a quota/429 error — never on an ordinary failure.
- which model answered is recorded (`llm.get_last_model_used()`) and
  surfaced in the brief's `run_notes.model_used`.
- `nodes/fetch.py:agent` caps itself at `MAX_AGENT_ROUNDS` real LLM calls per
  search pass, without spending an extra call just to stop.
- `cli.py` turns a propagated `QuotaExhaustedError` into one clean printed
  line and a non-zero exit, never a traceback.
"""

import sys

import pytest
from langchain_core.messages import AIMessage

from src.scout import config as scout_config
from src.scout import llm as llm_module
from src.scout.nodes.brief import write_brief
from src.scout.nodes.fetch import agent
from src.scout.nodes.stats import compute_stats
from src.scout.state import HiringRequest, Posting, SearchPlan


def _make_fake_chat_model(behaviors: dict):
    """Stands in for `ChatGoogleGenerativeAI`: supports exactly what
    `structured()`/`bind_tools_with_fallback()` need (`with_structured_output`/
    `bind_tools`, each returning a tiny runnable whose `.invoke()` either
    raises (per `behaviors[model_name]`) or returns a marker string naming
    which model answered."""

    class _Runnable:
        def __init__(self, name: str):
            self._name = name

        def invoke(self, x):
            behavior = behaviors[self._name]
            if behavior == "quota":
                raise RuntimeError(f"429 Resource has been exhausted for {self._name} (quota).")
            if behavior == "error":
                raise RuntimeError(f"transient failure for {self._name}")
            return f"answered-by-{self._name}"

    class _FakeChatModel:
        def __init__(self, *, model, **kwargs):
            self._model = model

        def with_structured_output(self, schema):
            return _Runnable(self._model)

        def bind_tools(self, tools):
            return _Runnable(self._model)

    return _FakeChatModel


@pytest.fixture(autouse=True)
def _reset_last_model_used():
    llm_module._last_model_used = None
    yield
    llm_module._last_model_used = None


def _patch_live(monkeypatch, behaviors: dict):
    monkeypatch.setattr(scout_config, "SCOUT_MODE", "live")
    monkeypatch.setattr(scout_config, "LLM_MODELS", list(behaviors.keys()))
    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", _make_fake_chat_model(behaviors))


# ---------------------------------------------------------------------------
# structured() / bind_tools_with_fallback(): fallback chaining + quota error
# ---------------------------------------------------------------------------


def test_structured_falls_back_to_next_model_on_ordinary_failure(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "error", "model-b": "ok"})
    runnable = llm_module.structured(HiringRequest)
    assert runnable.invoke("x") == "answered-by-model-b"
    assert llm_module.get_last_model_used() == "model-b"


def test_structured_raises_quota_exhausted_when_every_model_hits_429(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "quota", "model-b": "quota"})
    runnable = llm_module.structured(HiringRequest)
    with pytest.raises(llm_module.QuotaExhaustedError):
        runnable.invoke("x")


def test_structured_does_not_raise_quota_error_for_ordinary_failure_on_every_model(monkeypatch):
    """Every model failing isn't automatically a quota error - only a 429."""
    _patch_live(monkeypatch, {"model-a": "error", "model-b": "error"})
    runnable = llm_module.structured(HiringRequest)
    with pytest.raises(Exception) as exc_info:
        runnable.invoke("x")
    assert not isinstance(exc_info.value, llm_module.QuotaExhaustedError)


def test_bind_tools_with_fallback_moves_to_next_model_on_failure(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "error", "model-b": "ok"})
    runnable = llm_module.bind_tools_with_fallback([])
    assert runnable.invoke([]) == "answered-by-model-b"


def test_bind_tools_with_fallback_raises_quota_exhausted_when_every_model_hits_429(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "quota", "model-b": "quota"})
    runnable = llm_module.bind_tools_with_fallback([])
    with pytest.raises(llm_module.QuotaExhaustedError):
        runnable.invoke([])


def test_quota_exhausted_message_names_llm_models_env_var():
    msg = llm_module.quota_exhausted_message()
    assert "Gemini free-tier quota used up for all configured models" in msg
    assert "LLM_MODELS" in msg


# ---------------------------------------------------------------------------
# model_used surfaced in run notes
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


def test_write_brief_records_which_model_answered_in_run_notes():
    llm_module._record_model_used("gemini-2.0-flash")
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR"),
        "postings": [_posting(id=f"p{i}") for i in range(10)],
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
        "skills": [],
    }
    state.update(compute_stats(state))
    out = write_brief(state)
    assert out["brief"].run_notes.model_used == "gemini-2.0-flash"


# ---------------------------------------------------------------------------
# agent(): MAX_AGENT_ROUNDS caps real LLM calls, not just tool-call budget
# ---------------------------------------------------------------------------


def test_agent_stops_after_max_agent_rounds_without_another_llm_call(monkeypatch):
    def _must_not_be_called(tools):
        raise AssertionError("must not call the LLM once MAX_AGENT_ROUNDS is reached")

    monkeypatch.setattr("src.scout.nodes.fetch.bind_tools_with_fallback", _must_not_be_called)

    plan = SearchPlan(title_variants=["Data Analyst"], country="in", where="Bangalore", max_days_old=30, target_n=100)
    history = [AIMessage(content="", tool_calls=[]) for _ in range(scout_config.MAX_AGENT_ROUNDS)]
    out = agent({"plan": plan, "messages": history}, {"configurable": {}})
    assert out["messages"][-1].tool_calls == []


# ---------------------------------------------------------------------------
# cli.py: QuotaExhaustedError -> one clean line, no traceback, exit 1
# ---------------------------------------------------------------------------


def test_cli_prints_one_clean_line_and_exits_on_quota_exhausted(monkeypatch, capsys):
    import cli

    monkeypatch.setattr(cli, "run", lambda raw_input: (_ for _ in ()).throw(llm_module.QuotaExhaustedError("x")))
    monkeypatch.setattr(sys, "argv", ["cli.py", "Data", "Analyst,", "Bangalore"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert "Gemini free-tier quota used up for all configured models" in out
    assert "Traceback" not in out
