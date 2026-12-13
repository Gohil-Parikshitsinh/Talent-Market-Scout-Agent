"""Coverage for the Adzuna on-disk response cache (live mode only):

- a repeat (what, where, country, page, max_days_old) query is served from
  `.cache/adzuna/<hash>.json` instead of spending another real HTTP call,
- the cache expires after 24h,
- SCOUT_NO_CACHE=1 forces every call fresh,
- different query params produce different cache keys,
- `get_cached_adzuna_stats` tallies calls/cache_hits per run_id, and
  `write_brief` logs "Adzuna: N calls, M from cache" in the run notes only
  when there were any.

`tests/conftest.py`'s `isolated_adzuna_cache` fixture already redirects
`tools._ADZUNA_CACHE_DIR` to a fresh temp dir for every test, so nothing
here ever touches the real repo `.cache/` directory.
"""

import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from src.scout import config as scout_config
from src.scout import tools
from src.scout.nodes.brief import write_brief
from src.scout.nodes.stats import compute_stats
from src.scout.state import HiringRequest, Posting


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda seconds: None)


def _fake_response(request: httpx.Request, json_body: dict) -> httpx.Response:
    return httpx.Response(status_code=200, request=request, json=json_body)


def test_fetch_page_live_reuses_cache_on_repeat_query(monkeypatch):
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        return _fake_response(request, {"count": 1, "mean": 1.0, "results": []})

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    run_id = "cache-test-1"
    tools.clear_run_cache(run_id)

    first = tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)
    second = tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)

    assert calls["n"] == 1, "the second identical query must be served from cache, not a real call"
    assert first == second

    stats = tools.get_cached_adzuna_stats(run_id)
    assert stats == {"calls": 2, "cache_hits": 1}


def test_fetch_page_live_different_params_are_not_cache_hits(monkeypatch):
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        return _fake_response(request, {"count": 1, "mean": 1.0, "results": []})

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    run_id = "cache-test-2"
    tools.clear_run_cache(run_id)

    tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)
    tools._fetch_page_live("data analyst", "Bangalore", "in", 2, 30, run_id)  # different page

    assert calls["n"] == 2
    stats = tools.get_cached_adzuna_stats(run_id)
    assert stats == {"calls": 2, "cache_hits": 0}


def test_scout_no_cache_forces_every_call_fresh(monkeypatch):
    monkeypatch.setattr(scout_config, "SCOUT_NO_CACHE", True)
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        return _fake_response(request, {"count": 1, "mean": 1.0, "results": []})

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    run_id = "cache-test-3"
    tools.clear_run_cache(run_id)

    tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)
    tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)

    assert calls["n"] == 2, "SCOUT_NO_CACHE=1 must force a fresh call every time"
    stats = tools.get_cached_adzuna_stats(run_id)
    assert stats == {"calls": 2, "cache_hits": 0}


def test_cache_entry_expires_after_24_hours(monkeypatch):
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        return _fake_response(request, {"count": 1, "mean": 1.0, "results": []})

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    run_id = "cache-test-4"
    tools.clear_run_cache(run_id)

    tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)
    assert calls["n"] == 1

    # Back-date the cache file's timestamp past the 24h TTL.
    key = tools._adzuna_cache_key("data analyst", "Bangalore", "in", 1, 30)
    path = tools._adzuna_cache_path(key)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    stale_time = datetime.now(timezone.utc) - timedelta(hours=25)
    envelope["cached_at"] = stale_time.isoformat()
    path.write_text(json.dumps(envelope), encoding="utf-8")

    tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)
    assert calls["n"] == 2, "an expired (>24h) cache entry must be refetched, not reused"


def test_adzuna_errors_are_never_cached(monkeypatch):
    def fake_send(self, request, **kwargs):
        return httpx.Response(status_code=500, request=request, json={})

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    run_id = "cache-test-5"
    tools.clear_run_cache(run_id)

    result = tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30, run_id)
    assert result["error"]
    key = tools._adzuna_cache_key("data analyst", "Bangalore", "in", 1, 30)
    assert not tools._adzuna_cache_path(key).exists()


def test_get_cached_adzuna_stats_defaults_to_zero():
    assert tools.get_cached_adzuna_stats("never-seen-run-id") == {"calls": 0, "cache_hits": 0}


# ---------------------------------------------------------------------------
# write_brief: "Adzuna: N calls, M from cache" in run_notes.assumptions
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
        "postings": [_posting(id=f"p{i}") for i in range(10)],
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
        "skills": [],
    }
    state.update(compute_stats(state))
    return state


def test_write_brief_logs_adzuna_stats_when_calls_were_made(monkeypatch):
    run_id = "brief-adzuna-test-1"
    tools.clear_run_cache(run_id)
    tools._record_adzuna_call(run_id, from_cache=False)
    tools._record_adzuna_call(run_id, from_cache=True)

    out = write_brief(_brief_state(), config={"configurable": {"thread_id": run_id}})
    assert "Adzuna: 2 calls, 1 from cache" in out["brief"].run_notes.assumptions
    # Also in the graph's own top-level `assumptions` state, not just the
    # brief's own copy - cli.py/app.py's Details view reads `state["assumptions"]`
    # directly, so without this the note would only ever reach brief.md.
    assert "Adzuna: 2 calls, 1 from cache" in out["assumptions"]
    tools.clear_run_cache(run_id)


def test_write_brief_omits_adzuna_note_when_no_calls_were_made():
    out = write_brief(_brief_state(), config={"configurable": {"thread_id": "brief-adzuna-test-none"}})
    assert not any(a.startswith("Adzuna:") for a in out["brief"].run_notes.assumptions)
    assert not any(a.startswith("Adzuna:") for a in out["assumptions"])


def test_adzuna_note_reaches_the_graphs_own_assumptions_state():
    """End-to-end through the compiled graph (not a direct write_brief call):
    LangGraph must inject the *same* RunnableConfig/thread_id into write_brief
    as the one the invocation was started with, and the note must land in
    the graph's own top-level `assumptions` state, not just brief.run_notes -
    cli.py/app.py's Details view reads `state["assumptions"]` directly."""
    import uuid

    from src.scout.graph import build_graph

    graph = build_graph()
    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}

    # Simulate "2 live Adzuna calls already happened" for this run_id - mock
    # mode itself never calls _record_adzuna_call, so this stands in for what
    # a real SCOUT_MODE=live run's search_jobs calls would have recorded.
    tools._record_adzuna_call(thread_id, from_cache=False)
    tools._record_adzuna_call(thread_id, from_cache=True)

    result = graph.invoke({"raw_input": "Data Analyst, Bangalore"}, cfg)
    assert "Adzuna: 2 calls, 1 from cache" in result["assumptions"]
    assert "Adzuna: 2 calls, 1 from cache" in result["brief"].run_notes.assumptions
    tools.clear_run_cache(thread_id)


def test_write_brief_works_without_a_config_argument():
    """Existing direct unit-test calls (no `config`) must keep working."""
    out = write_brief(_brief_state())
    assert out["brief"] is not None
