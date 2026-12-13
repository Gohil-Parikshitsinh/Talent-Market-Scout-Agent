"""The agent<->tools search loop, dedupe/relevance filtering, and broadening.

docs/DESIGN.md §3: `agent (LLM.bind_tools) <-> tools (ToolNode)` runs until the
model stops calling tools, then `collect_and_dedupe` turns whatever
`search_jobs` fetched into the clean `postings` list the rest of the graph
counts on. `route_volume`/`broaden_plan` (docs/DESIGN.md's "enough postings or
fetch again" conditional edge) live partly here (`broaden_plan`) and partly in
`graph.py` (`route_volume`, a router, per docs/DESIGN.md §7 convention that routers
never mutate state).

Why `agent` is scripted deterministically in mock mode (not just "whatever the
mock feels like returning")
--------------------------------------------------------------------------
`llm.py`'s mock model answers `bind_tools(...).invoke(...)` by popping the
next batch off `TOOL_SCRIPT` (a FIFO) — it has no idea what a reasonable next
tool call *is*. So `agent` itself decides "what should be searched next" with
a small deterministic function (`_next_tool_calls`, by reading back our own
compact `search_jobs` JSON from message history) and, only in mock mode,
pushes exactly that decision onto `TOOL_SCRIPT` right before invoking the mock
model — making the mock "LLM" return precisely what a sensible real model
would plausibly have decided from the system prompt. In live mode nothing is
pushed; the real model decides from the system prompt + prior ToolMessages,
and the same `_next_tool_calls` budget math is still used as a hard
MAX_TOOL_CALLS guard so a confused real model can't loop forever either way.

Note on MAX_TOOL_CALLS scope: the budget is computed from `state["messages"]`
(ToolMessage count), and `broaden_plan` deliberately clears that history
before each new attempt (docs/DESIGN.md's fetch-node spec). So the guard caps tool
calls *per search pass* (initial search, or one broaden attempt), not
cumulatively across the whole run. With at most `MAX_FETCH_RETRIES` broadens,
a full run is still hard-bounded (never infinite), just at up to
`(MAX_FETCH_RETRIES + 1) * MAX_TOOL_CALLS` calls rather than exactly
`MAX_TOOL_CALLS` — a deliberate reading of "clear messages each loop" over
"guard the whole run", flagged here so it's an easy thing to revisit.
"""

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from ..config import (
    DEBUG_LOGS,
    MAX_AGENT_ROUNDS,
    MAX_FETCH_RETRIES,
    MAX_TOOL_CALLS,
    MIN_POSTINGS,
    RESULTS_PER_PAGE,
    SCOUT_MODE,
)
from ..llm import TOOL_SCRIPT, ModelConfigError, QuotaExhaustedError, bind_tools_with_fallback
from ..normalise import dedupe_postings
from ..state import AgentState, SearchPlan
from ..tools import get_cached_errors, get_cached_postings, search_jobs

logger = logging.getLogger(__name__)

_SYSTEM_MESSAGE_ID = "fetch-system-prompt"


def _run_id_from_config(cfg) -> str:
    """Mirrors tools._run_id_from_config: the graph's own thread_id is reused
    as the postings-cache key, see tools.py's module docstring for why."""
    if not cfg:
        return "default"
    return (cfg.get("configurable") or {}).get("thread_id") or "default"


def _build_system_prompt(plan: SearchPlan) -> str:
    variants = ", ".join(f"'{v}'" for v in plan.title_variants)
    return (
        "You are searching Adzuna for job postings to brief a hiring manager. "
        f"Search each of these title variants in where='{plan.where}', country='{plan.country}': "
        f"{variants}. Call search_jobs once per variant with page=1 and max_days_old={plan.max_days_old}. "
        f"Only call page=2 for a variant if its page=1 call returned a full page "
        f"({RESULTS_PER_PAGE} results) — a partial page means nothing more is there. "
        "IMPORTANT: issue ALL of these search_jobs calls together, as multiple parallel tool "
        "calls in a single response — do not call them one at a time across separate turns. "
        f"You have at most {MAX_AGENT_ROUNDS} turns total, so batch every call you can into "
        "each turn (all page-1 variants in your first turn; any needed page-2 follow-ups in "
        "your second). "
        "Stop calling tools once every variant (and its page 2 if it needed one) has been searched."
    )


def _parse_tool_messages(messages: list[BaseMessage]) -> list[dict]:
    """Reconstruct which (what, page) search_jobs calls already completed this
    turn-cycle, and whether each returned a full page, by reading back our own
    compact ToolMessage JSON — this is the only state `agent` needs to decide
    what's left to search, so it doesn't need a side-channel of its own."""
    calls = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        try:
            payload = json.loads(m.content)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and "what" in payload and "page" in payload:
            calls.append(payload)
    return calls


def _next_tool_calls(plan: SearchPlan, calls_made: list[dict], budget: int) -> list[dict]:
    """Deterministic "what to search next": every variant's page 1 first,
    then page 2 for any variant whose page 1 came back full. A variant whose
    call errored is treated as settled (tenacity already retried inside the
    tool; asking again every turn would loop forever on a dead API)."""
    if budget <= 0:
        return []

    page1_done = {c["what"] for c in calls_made if c.get("page") == 1}
    full_page1 = {c["what"] for c in calls_made if c.get("page") == 1 and c.get("returned") == RESULTS_PER_PAGE}
    page2_done = {c["what"] for c in calls_made if c.get("page") == 2}

    next_calls = [{"what": v, "page": 1} for v in plan.title_variants if v not in page1_done]
    if not next_calls:
        next_calls = [
            {"what": v, "page": 2} for v in plan.title_variants if v in full_page1 and v not in page2_done
        ]
    return next_calls[:budget]


def agent(state: AgentState, config) -> dict:
    """One turn of the search loop: decide (deterministically) what's left to
    search, hand it to the model, return whatever AIMessage comes back. The
    graph's `route_tool_calls` edge sends us back here after `tools` runs the
    calls, until this AIMessage has no tool_calls left -- the same stop signal
    in mock and live mode (see module docstring)."""
    plan = state["plan"]
    history = [m for m in state["messages"] if not isinstance(m, SystemMessage)]

    tool_calls_used = sum(1 for m in history if isinstance(m, ToolMessage))
    budget = MAX_TOOL_CALLS - tool_calls_used
    agent_rounds_used = sum(1 for m in history if isinstance(m, AIMessage))

    system_message = SystemMessage(content=_build_system_prompt(plan), id=_SYSTEM_MESSAGE_ID)

    # MAX_AGENT_ROUNDS is the quota-efficiency cap (docs/DESIGN.md §2): the prompt above asks
    # the model to batch every call into at most this many turns, so this stops the loop
    # *without spending another LLM call* once that budget is used, rather than relying on
    # the model to notice and stop calling tools on its own.
    if budget <= 0 or agent_rounds_used >= MAX_AGENT_ROUNDS:
        logger.info(
            "agent: stopping search loop (tool-call budget=%d, agent rounds used=%d/%d)",
            budget, agent_rounds_used, MAX_AGENT_ROUNDS,
        )
        return {"messages": [system_message, AIMessage(content="[fetch] tool-call/agent-round budget reached.", tool_calls=[])]}

    calls_made = _parse_tool_messages(history)
    next_calls = _next_tool_calls(plan, calls_made, budget)

    if SCOUT_MODE != "live" and next_calls:
        # See module docstring: pre-script the mock model's "decision" so the
        # loop is deterministic offline. Nothing pushed (empty queue) when
        # next_calls is empty correctly makes the mock return tool_calls=[].
        TOOL_SCRIPT.push(
            [
                {
                    "name": "search_jobs",
                    "args": {
                        "what": c["what"],
                        "where": plan.where,
                        "country": plan.country,
                        "page": c["page"],
                        "max_days_old": plan.max_days_old,
                    },
                    "id": f"call_{len(calls_made)}_{i}",
                }
                for i, c in enumerate(next_calls)
            ]
        )

    bound = bind_tools_with_fallback([search_jobs])
    # Gemini requires at least one non-system message in the request; this
    # kickoff HumanMessage is never added to `messages` state (only
    # system_message + ai_message are returned below) so it doesn't pollute
    # the persisted history or get re-sent as a duplicate next turn.
    try:
        ai_message = bound.invoke(
            [system_message, HumanMessage(content="Search for postings per the plan above."), *history]
        )
    except (QuotaExhaustedError, ModelConfigError):
        raise  # let this propagate all the way up to cli.py/app.py, never swallowed
    except Exception as exc:
        logger.warning("agent: tool-calling call failed (%s); stopping this search pass", exc, exc_info=DEBUG_LOGS)
        ai_message = AIMessage(content="[fetch] tool-calling call failed; stopping search loop.", tool_calls=[])
    return {"messages": [system_message, ai_message]}


# ---------------------------------------------------------------------------
# Relevance filter
# ---------------------------------------------------------------------------

_STOPWORDS = {"a", "an", "the", "of", "for", "and", "jobs", "job", "ii", "iii", "iv"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _title_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t and t not in _STOPWORDS}


def is_relevant(posting_title: str, role: str, title_variants: list[str]) -> bool:
    """Keep a posting if its title shares at least one meaningful token with
    the requested role or any searched title variant.

    Deliberately keyword-based rather than an LLM call per posting: the
    title_variants already came from an LLM/plan that understood the role, so
    a plain token overlap is enough to catch the rare off-topic result Adzuna
    includes anyway, without a model round-trip for every one of potentially
    hundreds of postings (docs/DESIGN.md's fetch-node spec allows an LLM check only
    "if genuinely ambiguous" — a token-overlap miss is rare enough in practice
    that a heuristic-only first pass is the right amount of machinery here).
    """
    posting_tokens = _title_tokens(posting_title)
    if not posting_tokens:
        return False
    wanted_tokens: set[str] = set()
    for text in [role, *title_variants]:
        wanted_tokens |= _title_tokens(text)
    return bool(posting_tokens & wanted_tokens)


def collect_and_dedupe(state: AgentState, config) -> dict:
    """Pull every posting `search_jobs` has cached for this run, dedupe, drop
    irrelevant titles, log API errors, and bump `fetch_attempts` -- this node
    runs once per pass through the agent<->tools loop (including the very
    first, pre-broaden pass), which is what makes `route_volume`'s
    `fetch_attempts <= MAX_FETCH_RETRIES` check line up with "broaden at most
    `MAX_FETCH_RETRIES` times" (see graph.py's `route_volume`/`broaden_plan`).
    """
    run_id = _run_id_from_config(config)
    plan = state["plan"]
    request = state["request"]

    raw_postings = get_cached_postings(run_id)
    deduped = dedupe_postings(raw_postings)
    variants = plan.title_variants if plan else []
    relevant = [p for p in deduped if is_relevant(p.title, request.role, variants)]

    dropped = len(deduped) - len(relevant)
    if dropped:
        logger.info("collect_and_dedupe: filtered out %d irrelevant posting(s)", dropped)

    new_errors = [e for e in get_cached_errors(run_id) if e not in state["api_errors"]]
    api_errors = state["api_errors"] + new_errors

    new_fetch_attempts = state["fetch_attempts"] + 1
    assumptions = state["assumptions"]
    if len(relevant) < MIN_POSTINGS and new_fetch_attempts > MAX_FETCH_RETRIES:
        assumptions = assumptions + [
            f"Only {len(relevant)} relevant posting(s) found after {MAX_FETCH_RETRIES} broaden "
            "attempt(s); continuing with the data collected so far rather than broadening further."
        ]

    return {
        "postings": relevant,
        "fetch_attempts": new_fetch_attempts,
        "api_errors": api_errors,
        "assumptions": assumptions,
    }


def broaden_plan(state: AgentState) -> dict:
    """Widen the search plan on a thin market, per docs/DESIGN.md's two-attempt
    broaden strategy: attempt 1 (first time here, `fetch_attempts == 1`) adds
    title wording and drops seniority; attempt 2 widens location and recency.
    `fetch_attempts` is only ever incremented by `collect_and_dedupe`, so its
    value here *is* the attempt number `route_volume` just routed on.
    """
    plan = state["plan"]
    request = state["request"]
    attempt = state["fetch_attempts"]

    if attempt <= 1:
        extra_variants = [request.role, f"{request.role} jobs", f"senior {request.role}", f"junior {request.role}"]
        variants = list(plan.title_variants)
        for v in extra_variants:
            if v and v.strip().lower() not in {x.strip().lower() for x in variants}:
                variants.append(v)
        new_plan = plan.model_copy(update={"title_variants": variants[:6]})
        note = (
            f"Only {len(state['postings'])} posting(s) found for {plan.title_variants}; broadened to "
            f"more title phrasings and dropped any seniority qualifier (now searching: "
            f"{new_plan.title_variants})."
        )
    else:
        where_parts = [p.strip() for p in plan.where.split(",") if p.strip()]
        wider_where = where_parts[-1] if len(where_parts) > 1 else (request.country or plan.where)
        new_plan = plan.model_copy(update={"where": wider_where, "max_days_old": 60})
        note = (
            f"Still thin after broadening titles ({len(state['postings'])} posting(s)); widened location "
            f"from '{plan.where}' to '{wider_where}' and extended recency to 60 days."
        )

    logger.info("broaden_plan (attempt %d): %s", attempt, note)
    return {
        "plan": new_plan,
        "assumptions": state["assumptions"] + [note],
        # Clear the agent<->tools message history so the next loop starts
        # fresh against the new plan, rather than growing context forever
        # across broaden attempts (docs/DESIGN.md's fetch-node spec).
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
    }
