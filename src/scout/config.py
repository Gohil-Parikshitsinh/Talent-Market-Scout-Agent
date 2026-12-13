"""Environment configuration and fixed thresholds.

All magic numbers live here (docs/DESIGN.md §7: "No magic numbers in nodes") so every
node/router can be read and reasoned about without hunting for constants, and so a
human can defend every number in one place during a live walkthrough.
"""

import os

from dotenv import load_dotenv

# Populate os.environ from a local .env if one exists (Phase 7 live runs);
# a no-op when there is no .env, so this never requires secrets in mock mode.
load_dotenv()

# ---------------------------------------------------------------------------
# Mode switch (docs/DESIGN.md §11): "mock" never touches the network and is the
# default so an accidental `python cli.py ...` during development/tests can
# never burn API quota or require secrets. Only a human explicitly exporting
# SCOUT_MODE=live (Phase 7, with real keys in .env) uses the real APIs.
# ---------------------------------------------------------------------------
SCOUT_MODE = os.getenv("SCOUT_MODE", "mock")

# --- LLM (Gemini via langchain-google-genai) --------------------------------
# Read with safe empty-string/default fallbacks so SCOUT_MODE=mock never
# requires a real .env to exist at all.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

# Comma-separated, in priority order: the free tier allows only ~20 requests
# per day *per model*, so `llm.py` builds one `ChatGoogleGenerativeAI` per
# entry here and chains them with `.with_fallbacks()` - a 429 (quota
# exhausted) or any other failure on one model automatically moves to the
# next, and only raises `QuotaExhaustedError` once every model in the chain
# has been tried and failed on quota.
#
# Deliberately NO dead default model id here: a model that happens to work
# today can stop existing tomorrow (Gemini model ids get retired), so
# silently falling back to a hardcoded name would just swap one way of
# failing live mode for a worse, harder-to-diagnose one. `LLM_MODEL`
# (singular) is accepted as a back-compat fallback if `LLM_MODELS` isn't
# set; if neither is set, this is `[]` and `llm.py` raises `ModelConfigError`
# ("Set LLM_MODELS in .env...") the first time live mode needs a model,
# rather than ever silently using a model nobody configured.
LLM_MODELS = [
    m.strip()
    for m in (os.getenv("LLM_MODELS") or os.getenv("LLM_MODEL") or "").split(",")
    if m.strip()
]

# "DEBUG" keeps full tracebacks on quiet, expected LLM/API failures (every
# node logs those as a one-line `logger.warning(..., exc_info=DEBUG_LOGS)`
# rather than `logger.exception`, so a normal run's log never prints one);
# anything else (the default) keeps logs to that one line.
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
DEBUG_LOGS = LOG_LEVEL.upper() == "DEBUG"

# --- Adzuna Jobs API ---------------------------------------------------------
ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID", "")
ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY", "")
# Default country scope when a request doesn't make one inferable; Adzuna
# partitions its whole catalogue by country so *some* value is always needed.
ADZUNA_COUNTRY = os.getenv("ADZUNA_COUNTRY", "in")

# Live mode caches each raw Adzuna response under .cache/adzuna/ (24h expiry,
# see tools.py) so re-running the same what/where/country/page/max_days_old
# query doesn't spend another API call. Set to force every call fresh
# (e.g. while iterating on a fixture or chasing a live bug) without having to
# delete the cache directory by hand.
SCOUT_NO_CACHE = os.getenv("SCOUT_NO_CACHE", "") == "1"

# ---------------------------------------------------------------------------
# Fixed thresholds — docs/DESIGN.md §3 "Fixed thresholds". Keeping these as plain
# module constants (not env-configurable) is deliberate: they encode the
# assessment's non-negotiable behaviour (e.g. "broaden at most 2 times"), and
# letting them drift via env vars would make that contract untestable.
# ---------------------------------------------------------------------------

# Below this many postings we don't trust the stats yet and try to broaden first.
MIN_POSTINGS = 30

# broaden_plan -> refetch may run at most this many times before we give up and
# say so in the brief, rather than looping forever on a thin market.
MAX_FETCH_RETRIES = 2

# clarify() may interrupt the user at most this many times; after that we must
# apply a documented default rather than ask forever (no infinite HITL loop).
MAX_CLARIFY_ROUNDS = 2

# Postings per LLM skill-extraction batch. Raised from the original 40 to
# 100 (quota-efficiency pass): with a free tier of ~20 requests/day/model, a
# whole run's skill extraction should cost one call for a typical ~100-ish
# posting result set, not several — still well within "batch always" (docs/DESIGN.md
# §2), just a bigger batch.
BATCH_SIZE = 100

# Guard on the agent<->tools loop so a confused model can't call search_jobs
# forever and burn the whole Adzuna/Gemini quota on one run.
MAX_TOOL_CALLS = 8

# Hard cap on how many times the `agent` node may actually call the LLM in
# one agent<->tools search pass (quota-efficiency pass), regardless of
# MAX_TOOL_CALLS: the agent prompt asks the model to issue every title
# variant's search_jobs call together as parallel tool calls in one turn, so
# round 1 should cover everything and round 2 only needs to confirm nothing
# is left (or do one page-2 follow-up) — two real LLM calls per pass, never
# more, even if a confused model would otherwise keep calling tools forever.
MAX_AGENT_ROUNDS = 2

# Adzuna results-per-page requested on each call.
RESULTS_PER_PAGE = 50

# --- Confidence levels (computed in code; the LLM may never override this) --
CONFIDENCE_HIGH_MIN = 30    # n >= this -> "High"
CONFIDENCE_MEDIUM_MIN = 10  # this <= n < CONFIDENCE_HIGH_MIN -> "Medium"; below -> "Low"

# --- Salary handling ---------------------------------------------------------
# Need at least this many *non-predicted* disclosures before we report salary
# stats at all; otherwise a handful of guessed numbers would look authoritative.
SALARY_MIN_DISCLOSURES = 5

# Salary normalisation breakpoints (docs/DESIGN.md §3): a raw value below this is
# almost certainly an hourly rate, not an annual/monthly salary.
SALARY_HOURLY_CUTOFF = 500
# A raw value at/above SALARY_HOURLY_CUTOFF but below this (for non-INR
# currencies) is treated as a monthly figure; at/above it, as already-annual.
SALARY_MONTHLY_CUTOFF = 20000
