"""intake: turn the user's free-text request into a structured `HiringRequest`.

Also responsible for seeding every other list/counter field in `AgentState` to
an empty value, so callers (cli.py, app.py, tests) only ever need to supply
`{"raw_input": "..."}` as the initial state — intake is always the first node
(START -> intake), so this is a safe, single place to do it.

Phase 6 extra: also applies and refreshes a remembered country/currency
preference via the graph's `InMemoryStore` (see `graph.py::build_graph`'s
`store` param). This runs *before* `assess_clarity`, so a remembered country
can turn an otherwise-ambiguous request (missing country) clear without ever
asking again — see `_load_prefs`/`_save_prefs` below.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_config, get_store

from .. import config
from ..llm import ModelConfigError, QuotaExhaustedError, structured
from ..prompts import INTAKE_SYSTEM_PROMPT
from ..state import AgentState, HiringRequest

logger = logging.getLogger(__name__)

# Namespace for the cross-thread prefs store. A tuple namespace plus a
# per-"user" key is the standard LangGraph BaseStore shape (store.put(ns, key, value)).
_PREFS_NAMESPACE = ("scout_prefs",)
_PREFS_KEY = "country_currency"


def _user_id() -> str:
    """Stable key to store prefs under. `app.py` sets `configurable.user_id`
    to a per-browser-session uuid; `cli.py`/tests never set one, which is
    fine — falling back to a fixed "default" key just means "one user per
    process", which is true for both of those callers anyway (docs/DESIGN.md §6:
    "simplicity wins")."""
    try:
        return get_config().get("configurable", {}).get("user_id", "default")
    except RuntimeError:
        # Not running inside a graph node (e.g. a unit test calling intake()
        # directly without a store) — no prefs to read/write, not an error.
        return "default"


def _load_prefs() -> dict:
    """Best-effort read; a missing/misconfigured store must never break intake."""
    try:
        item = get_store().get(_PREFS_NAMESPACE, _user_id())
        return dict(item.value) if item else {}
    except Exception:
        logger.debug("intake: no prefs store available, skipping", exc_info=True)
        return {}


def _save_prefs(country: str | None, currency: str | None) -> None:
    """Best-effort write of whatever we resolved this run, so the *next*
    request (same user_id, same process) can reuse it. Never raises."""
    if not country and not currency:
        return
    try:
        get_store().put(_PREFS_NAMESPACE, _user_id(), {"country": country, "currency": currency})
    except Exception:
        logger.debug("intake: couldn't save prefs", exc_info=True)


def intake(state: AgentState) -> dict:
    raw_input = state["raw_input"]
    llm = structured(HiringRequest)
    request = None
    if llm is not None:
        try:
            request = llm.invoke(
                [SystemMessage(content=INTAKE_SYSTEM_PROMPT), HumanMessage(content=raw_input)]
            )
        except (QuotaExhaustedError, ModelConfigError):
            raise  # unrecoverable this run (quota/config); let cli.py/app.py handle it
        except Exception as exc:
            # Never raise out of a node for an external-call failure (docs/DESIGN.md §7). One
            # quiet line, not a traceback, unless LOG_LEVEL=DEBUG.
            logger.warning("intake: structured parse of raw_input failed (%s)", exc, exc_info=config.DEBUG_LOGS)
            request = None

    if request is None:
        # Fallback so the graph can still proceed even if the model/mock is unavailable:
        # a naive comma split is a reasonable first guess at role/location.
        parts = [p.strip() for p in raw_input.split(",") if p.strip()]
        request = HiringRequest(
            role=parts[0] if parts else raw_input.strip(),
            location=", ".join(parts[1:]) if len(parts) > 1 else "",
        )

    # Apply a remembered country/currency only where this request didn't
    # already state its own (never overrides an explicit parse) — then
    # refresh the stored pref with whatever we end up with, so it's always
    # the *last-used* country/currency, not just the first-ever one.
    prefs = _load_prefs()
    updates = {}
    if not request.country and prefs.get("country"):
        updates["country"] = prefs["country"]
    if not request.currency and prefs.get("currency"):
        updates["currency"] = prefs["currency"]
    if updates:
        request = request.model_copy(update=updates)
    _save_prefs(request.country, request.currency)

    return {
        "request": request,
        "clarity": None,
        "qa_log": [],
        "clarify_rounds": 0,
        "plan": None,
        "messages": [],
        "postings": [],
        "fetch_attempts": 0,
        "api_errors": [],
        "stats": None,
        "batch_results": [],
        "skills": [],
        "assumptions": [],
        "brief": None,
    }
