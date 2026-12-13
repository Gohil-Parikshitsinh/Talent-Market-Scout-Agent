"""Adzuna Jobs API client + the `search_jobs` tool bound to the fetch-loop LLM.

docs/DESIGN.md §11: this module is the *only* place that knows how to reach the
real Adzuna API, and the only place that knows how to stand in for it with
fixtures when `SCOUT_MODE != "live"` (the default). Everything downstream
(`nodes/fetch.py`) only ever calls the `search_jobs` tool and never touches
httpx or the fixtures directly, so the mock/live switch stays in one file,
same pattern as `llm.py`.

Why a module-level cache instead of returning full postings to the model
--------------------------------------------------------------------------
`search_jobs` is read by an LLM (real or mock) deciding what to search next;
sending it 50 full `Posting` objects per call would blow through context for
no benefit (the model never needs posting bodies, only "did this query find
enough to move on"). So the tool returns a compact summary to the model and
stashes the real `Posting` list in `_POSTINGS_CACHE`, keyed by the graph's own
`thread_id` (threaded in automatically via the reserved `config: RunnableConfig`
tool parameter — LangChain excludes a parameter with that exact name/type from
the schema shown to the model and auto-injects the live `RunnableConfig` at
call time, see langchain_core.tools.base). `collect_and_dedupe` (nodes/fetch.py)
reads the same cache via `get_cached_postings`. Using the existing `thread_id`
rather than inventing a new `run_id` state field keeps `state.py` untouched
(it's frozen after Phase 1) and is already unique per CLI/Streamlit run.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from . import config
from .state import Posting

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Per-run caches. Module-level and keyed by thread_id (not cleared between
# runs within one process) so analysis nodes can retrieve the *full* posting
# list the tool actually fetched; a long-lived server process would eventually
# want an eviction policy, but for a CLI/Streamlit-single-session tool this
# simple dict is the right amount of complexity (docs/DESIGN.md: avoid speculative
# abstraction) — see Open Issues in the Phase 2 handoff report.
# ---------------------------------------------------------------------------
_POSTINGS_CACHE: dict[str, list[Posting]] = {}
_ERRORS_CACHE: dict[str, list[str]] = {}

# Sentinel `what` values a caller (test or node) can pass to force a specific
# failure mode without touching the network, in *either* mode — this keeps
# "network off / bad key" scenarios testable the same way mock or live
# (docs/DESIGN.md §11 + search module "done when": network off != crash).
_SIMULATED_FAILURES = {
    "__429__": "simulated HTTP 429 (rate limited)",
    "__timeout__": "simulated request timeout",
    "__500__": "simulated HTTP 500 (server error)",
}


def _run_id_from_config(cfg: Optional[RunnableConfig]) -> str:
    """The graph's `thread_id` doubles as our cache key; falls back to
    'default' so direct unit-test calls (no RunnableConfig at all) still work."""
    if not cfg:
        return "default"
    return (cfg.get("configurable") or {}).get("thread_id") or "default"


def get_cached_postings(run_id: str) -> list[Posting]:
    """Full `Posting` list every `search_jobs` call has accumulated for this
    run so far (across every title variant, page and broaden attempt)."""
    return list(_POSTINGS_CACHE.get(run_id, []))


def get_cached_errors(run_id: str) -> list[str]:
    return list(_ERRORS_CACHE.get(run_id, []))


def clear_run_cache(run_id: str) -> None:
    """Not called anywhere in the main pipeline (each CLI/Streamlit run gets a
    fresh thread_id, so there's nothing to clear) — exposed for tests that
    reuse a fixed run_id across cases and need a clean slate."""
    _POSTINGS_CACHE.pop(run_id, None)
    _ERRORS_CACHE.pop(run_id, None)


# ---------------------------------------------------------------------------
# Raw Adzuna result -> Posting
# ---------------------------------------------------------------------------


def _parse_predicted(value: Any) -> bool:
    """Adzuna (and our fixtures, deliberately) represent this as 0/1 *or*
    true/false depending on client/version — docs/DESIGN.md §11 requires both be
    parsed, so this normalises either representation to a real bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return False


def _raw_to_posting(raw: dict) -> Optional[Posting]:
    """One Adzuna result -> `Posting`, or None for a malformed record.

    Never raises: a single bad record (missing id, unexpected type) must not
    take down the whole search_jobs call. Logged and skipped instead.
    """
    try:
        posting_id = raw.get("id")
        if posting_id is None:
            return None
        company = (raw.get("company") or {}).get("display_name") or "Unknown"
        location = (raw.get("location") or {}).get("display_name") or ""
        description = (raw.get("description") or "")[:500]
        return Posting(
            id=str(posting_id),
            title=raw.get("title") or "",
            company=company,
            location=location,
            salary_min=raw.get("salary_min"),
            salary_max=raw.get("salary_max"),
            salary_is_predicted=_parse_predicted(raw.get("salary_is_predicted")),
            created=raw.get("created") or "",
            description=description,
            contract_time=raw.get("contract_time"),
            url=raw.get("redirect_url") or "",
        )
    except Exception:
        logger.warning("tools.search_jobs: skipping malformed Adzuna result %r", raw, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Live Adzuna HTTP call
# ---------------------------------------------------------------------------


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TimeoutException):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception(_is_retryable),
)
def _request_adzuna(what: str, where: str, country: str, page: int, max_days_old: int) -> dict:
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": config.ADZUNA_APP_ID,
        "app_key": config.ADZUNA_APP_KEY,
        "what": what,
        "where": where,
        "results_per_page": config.RESULTS_PER_PAGE,
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    with httpx.Client(timeout=15) as client:
        response = client.get(url, params=params)
        response.raise_for_status()
        return response.json()


def _fetch_page_live(what: str, where: str, country: str, page: int, max_days_old: int) -> dict:
    try:
        return _request_adzuna(what, where, country, page, max_days_old)
    except Exception as exc:
        # Final failure after tenacity's 3 attempts (or a non-retryable error):
        # return the same {"error", "results": []} shape a mock failure
        # returns, never raise — docs/DESIGN.md §7 "never raise out of a node for
        # external failures" extends to the client it calls.
        logger.warning("Adzuna request failed: %s", exc)
        return {"error": str(exc), "results": [], "count": 0}


# ---------------------------------------------------------------------------
# Mock Adzuna (fixtures)
# ---------------------------------------------------------------------------

_FIXTURES_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "adzuna"

# (what keywords, where keywords) -> fixture base name. Matched as
# case-insensitive substrings so every title variant plan_search generates
# (e.g. "Data Analyst", "Data Analyst jobs") still hits the same fixture.
_MOCK_ROUTES: list[tuple[tuple[str, ...], tuple[str, ...], str]] = [
    (("data analyst",), ("bangalore", "bengaluru"), "data_analyst_bangalore"),
    (("software engineer",), ("austin",), "software_engineer_austin"),
    (("civil engineer",), ("texas",), "civil_engineer_texas"),
]
_SPARSE_FALLBACK = "niche_small_town"


def _load_fixture(name: str) -> dict:
    return json.loads((_FIXTURES_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _match_route(what: str, where: str) -> Optional[str]:
    what_low, where_low = what.lower(), where.lower()
    for what_keys, where_keys, base in _MOCK_ROUTES:
        if any(k in what_low for k in what_keys) and any(k in where_low for k in where_keys):
            return base
    return None


def _fetch_page_mock(what: str, where: str, country: str, page: int, max_days_old: int) -> dict:
    if what == "__empty__":
        return _load_fixture("empty")

    base = _match_route(what, where)
    if base is None:
        # Unmatched what/where -> sparse fixture (docs/DESIGN.md §11), but only
        # has data on page 1; later pages run out gracefully, not an error.
        return _load_fixture(_SPARSE_FALLBACK) if page == 1 else _load_fixture("empty")

    fixture_name = f"{base}_page{page}"
    if (_FIXTURES_DIR / f"{fixture_name}.json").exists():
        return _load_fixture(fixture_name)
    # Matched a role/location we have fixtures for, but not this many pages of
    # them -> Adzuna-style "ran out of results", not a failure.
    return _load_fixture("empty")


def _fetch_page(what: str, where: str, country: str, page: int, max_days_old: int) -> dict:
    """Single dispatch point: simulated failures first (either mode), then
    live vs mock — so nothing downstream of this function needs to know or
    care which mode produced the result."""
    if what in _SIMULATED_FAILURES:
        return {"error": _SIMULATED_FAILURES[what], "results": [], "count": 0}
    if config.SCOUT_MODE == "live":
        return _fetch_page_live(what, where, country, page, max_days_old)
    return _fetch_page_mock(what, where, country, page, max_days_old)


# ---------------------------------------------------------------------------
# The tool itself
# ---------------------------------------------------------------------------


@tool
def search_jobs(
    what: str,
    where: str,
    country: str,
    page: int = 1,
    max_days_old: int = 30,
    config: RunnableConfig = None,  # noqa: A002 - reserved name, see module docstring
) -> str:
    """Search Adzuna job postings for a given title, location and country.

    Use this once per title variant from the search plan, with page=1 first.
    Only call page=2 for a variant whose page=1 call returned a full page of
    results (check "returned" in the JSON you get back against the requested
    page size) — a partial page means there's nothing more to find for that
    variant. `country` must be the ISO-2 Adzuna country code (e.g. "in",
    "us"). Returns a compact JSON summary (never the full postings, to keep
    this conversation small): {what, where, page, returned, count, error,
    samples: [{title, company, location}, ...]}.
    """
    run_id = _run_id_from_config(config)
    raw = _fetch_page(what, where, country, page, max_days_old)

    error = raw.get("error")
    postings = [p for p in (_raw_to_posting(r) for r in raw.get("results", [])) if p is not None]

    if postings:
        _POSTINGS_CACHE.setdefault(run_id, []).extend(postings)
    if error:
        _ERRORS_CACHE.setdefault(run_id, []).append(
            f"search_jobs(what={what!r}, where={where!r}, page={page}): {error}"
        )

    summary = {
        "what": what,
        "where": where,
        "page": page,
        "returned": len(postings),
        "count": raw.get("count"),
        "error": error,
        "samples": [
            {"title": p.title, "company": p.company, "location": p.location} for p in postings[:10]
        ],
    }
    return json.dumps(summary)
