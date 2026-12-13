"""API 429/timeout/500 handling (docs/DESIGN.md §2 "graceful handling... API
429/timeouts/errors" + search module's "network off != crash" done-when).

Three layers tested:
1. `search_jobs` sentinel short-circuit (`__429__`/`__timeout__`/`__500__`),
   used throughout the rest of the test suite to simulate failures without
   touching the network at all.
2. The real tenacity retry policy on `_request_adzuna`/`_fetch_page_live`
   (the actual live-mode HTTP path), with `httpx.Client.send` monkeypatched
   to fail transiently then recover, and to fail permanently — confirming
   retries happen and a permanent failure degrades to an error dict rather
   than raising.
3. A full graph run where every `search_jobs` call fails: `api_errors` is
   populated and a `brief` is still produced (never a crash), end to end.
"""

import uuid

import httpx
import pytest

from src.scout import tools
from src.scout.graph import build_graph
from src.scout.tools import search_jobs


# ---------------------------------------------------------------------------
# 1. Sentinel short-circuit (used everywhere else as "simulate a dead API").
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sentinel,expected_substring",
    [
        ("__429__", "429"),
        ("__timeout__", "timeout"),
        ("__500__", "500"),
    ],
)
def test_search_jobs_sentinel_failures_return_error_not_raise(sentinel, expected_substring):
    import json

    out = json.loads(search_jobs.invoke({"what": sentinel, "where": "Bangalore", "country": "in"}))
    assert out["returned"] == 0
    assert out["error"] is not None
    assert expected_substring in out["error"]


def test_search_jobs_sentinel_failure_is_cached_as_an_api_error():
    run_id = f"test-{uuid.uuid4()}"
    tools.clear_run_cache(run_id)
    run_config = {"configurable": {"thread_id": run_id}}
    search_jobs.invoke({"what": "__429__", "where": "Bangalore", "country": "in"}, config=run_config)
    errors = tools.get_cached_errors(run_id)
    assert len(errors) == 1
    assert "429" in errors[0]
    tools.clear_run_cache(run_id)


def test_empty_sentinel_returns_no_results_and_no_error():
    import json

    out = json.loads(search_jobs.invoke({"what": "__empty__", "where": "Bangalore", "country": "in"}))
    assert out["returned"] == 0
    assert out["error"] is None


# ---------------------------------------------------------------------------
# 2. The real tenacity retry path (`_request_adzuna` / `_fetch_page_live`),
# independent of SCOUT_MODE — these call the live-path functions directly
# with httpx itself monkeypatched, never touching the real network (the
# autouse `block_network` fixture's replacement is itself replaced here, for
# the duration of each test only).
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_real_sleep(monkeypatch):
    """Retries would otherwise really sleep (1s/2s/4s exponential backoff);
    patch tenacity's sleep strategy so these tests stay well under budget."""
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda seconds: None)


def _fake_response(status_code: int, request: httpx.Request, json_body=None) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=request, json=json_body or {})


def test_tenacity_retries_on_429_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return _fake_response(429, request)
        return _fake_response(200, request, {"count": 1, "mean": 1.0, "results": []})

    monkeypatch.setattr(httpx.Client, "send", fake_send)

    result = tools._request_adzuna("data analyst", "Bangalore", "in", 1, 30)
    assert calls["n"] == 2  # one failure, one retry that succeeded
    assert result["count"] == 1


def test_tenacity_retries_on_500_then_succeeds(monkeypatch):
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            return _fake_response(503, request)
        return _fake_response(200, request, {"count": 0, "mean": 0.0, "results": []})

    monkeypatch.setattr(httpx.Client, "send", fake_send)

    result = tools._request_adzuna("data analyst", "Bangalore", "in", 1, 30)
    assert calls["n"] == 3
    assert result["count"] == 0


def test_tenacity_does_not_retry_non_retryable_4xx(monkeypatch):
    """A 400 (bad request) is a client error, not transient — retrying it
    would just waste the retry budget on something that will never succeed,
    so `_is_retryable` must say no and tenacity must re-raise immediately."""
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        return _fake_response(400, request)

    monkeypatch.setattr(httpx.Client, "send", fake_send)

    with pytest.raises(httpx.HTTPStatusError):
        tools._request_adzuna("data analyst", "Bangalore", "in", 1, 30)
    assert calls["n"] == 1


def test_fetch_page_live_exhausts_retries_and_returns_error_not_raise(monkeypatch):
    """After 3 failed attempts (tenacity's stop_after_attempt(3)), the
    live-path wrapper must degrade to the same {"error", "results": []} shape
    a mock failure returns — docs/DESIGN.md §7: never raise out of this layer."""
    calls = {"n": 0}

    def fake_send(self, request, **kwargs):
        calls["n"] += 1
        return _fake_response(500, request)

    monkeypatch.setattr(httpx.Client, "send", fake_send)

    result = tools._fetch_page_live("data analyst", "Bangalore", "in", 1, 30)
    assert calls["n"] == 3  # exhausted all 3 attempts
    assert result["results"] == []
    assert result["error"]


# ---------------------------------------------------------------------------
# 3. Mid-run: every search_jobs call fails, but the graph still reaches a
# brief, with the failures logged in api_errors (and surfaced into
# brief.run_notes.errors) rather than crashing the run.
# ---------------------------------------------------------------------------


def test_api_failures_mid_run_are_logged_and_brief_still_produced():
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # Role "__429__" makes every search_jobs call plan_search/agent issues
    # hit the 429 sentinel (an exact "what" match, see tools.py's
    # _SIMULATED_FAILURES), simulating a fully dead API for this whole run.
    result = graph.invoke({"raw_input": "__429__, Bangalore"}, cfg)

    assert "__interrupt__" not in result
    assert result["api_errors"], "every search_jobs call failed; api_errors must not be empty"
    assert all("429" in e for e in result["api_errors"])

    brief = result["brief"]
    assert brief is not None, "write_brief must still produce a brief when every fetch failed"
    # Every search failed -> 0 relevant postings -> genuinely thin data, so
    # fewer than 4 insights is correct here (no filler/padding allowed).
    assert 1 <= len(brief.insights) <= 7
    assert brief.run_notes.errors, "the logged api_errors must be surfaced into run_notes.errors"
