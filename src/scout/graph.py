"""StateGraph wiring for the Talent Market Scout Agent.

Phase 1 wires START -> intake -> assess_clarity -> (clarify loop | default) ->
plan_search, then a chain of trivial pass-through stubs standing in for the
rest of the pipeline (docs/DESIGN.md §3 diagram), so the graph compiles end-to-end
and the overall shape is visible before Phase 2/3/4 fill each stub in.

Phase 3 (analysis) replaced the compute_stats/fan_out_analyse/
merge_analysis stubs with real nodes: compute_stats -> (fan_out router,
Send-based) -> analyse_batch (xN, parallel) -> merge_analysis. Phase 2
(search) replaced `agent`/`collect_and_dedupe` with the real
agent<->tools search loop below. Phase 4 (brief) replaced the
`write_brief`/`render` stubs: `write_brief` (structured-output MarketBrief,
with number-validation retry + deterministic template fallback) lives in
`nodes/brief.py`; `render` is the small terminal no-op node defined below
(actual `brief.json`/`brief.md` writing is a caller concern — see `render()`'s
own docstring and `cli.py::save_run`).

Routers return string literals matching edge names (docs/DESIGN.md §7) and are the
only place allowed to decide "what happens next" — nodes never do. The one
exception is `fan_out` (Send-based conditional edge), which is the standard
LangGraph map-reduce pattern: it returns a *list* of `Send` objects instead of
a string, one per analyse_batch dispatch.
"""

import logging
from typing import Optional

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from . import config
from .nodes.analyse import analyse_batch, fan_out, merge_analysis
from .nodes.brief import write_brief
from .nodes.clarify import assess_clarity, clarify
from .nodes.fetch import agent, broaden_plan, collect_and_dedupe
from .nodes.intake import intake
from .nodes.plan import plan_search
from .nodes.stats import compute_stats
from .schemas import Insight, MarketBrief, Outlook, Recommendations, RunNotes
from .state import (
    AgentState,
    ClarityCheck,
    HiringRequest,
    MarketStats,
    Posting,
    QA,
    SearchPlan,
    SkillBatch,
    SkillCount,
)
from .tools import search_jobs

logger = logging.getLogger(__name__)


def apply_clarify_default(state: AgentState) -> dict:
    """Reached only when clarify_rounds has hit MAX_CLARIFY_ROUNDS and the
    request is still judged unclear: stop asking, proceed with the request as
    given, and say exactly what we assumed (docs/DESIGN.md's "say so in the brief"
    rule) rather than silently guessing."""
    request = state["request"]
    clarity = state.get("clarity")
    reason = clarity.reason if clarity else "still ambiguous"

    updated_request = request
    if not request.country:
        # The one default genuinely needed to search at all: Adzuna requires
        # a country. Everything else (role/location as given) is left as-is.
        updated_request = request.model_copy(update={"country": config.ADZUNA_COUNTRY})

    note = (
        f"Clarification exhausted after {state['clarify_rounds']} round(s) without a clear answer "
        f"({reason}); proceeding with role='{updated_request.role}', location='{updated_request.location}', "
        f"country='{updated_request.country}'."
    )
    logger.info("apply_clarify_default: %s", note)
    return {"request": updated_request, "assumptions": state["assumptions"] + [note]}


def route_clarity(state: AgentState) -> str:
    clarity = state.get("clarity")
    if clarity is not None and clarity.is_clear:
        return "plan_search"
    if state["clarify_rounds"] < config.MAX_CLARIFY_ROUNDS:
        return "clarify"
    return "apply_clarify_default"


# ---------------------------------------------------------------------------
# Routers for the Phase 2 agent<->tools / broaden loop (docs/DESIGN.md §3's two
# conditional edges: "clarify or skip" above, "enough postings or fetch
# again" below). `write_brief_stub`/`render_stub` further down are Phase 4's
# remaining placeholders.
# ---------------------------------------------------------------------------


def route_tool_calls(state: AgentState) -> str:
    """docs/DESIGN.md §3's `agent (LLM.bind_tools) <-> tools (ToolNode)` edge: keep
    looping while the last AIMessage asked for tool calls, otherwise the
    search loop for this pass is done and dedupe can run. Same stop signal in
    mock mode (empty `TOOL_SCRIPT` -> empty `tool_calls`) and live mode (the
    real model simply stops calling tools)."""
    last = state["messages"][-1] if state["messages"] else None
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "collect_and_dedupe"


def route_volume(state: AgentState) -> str:
    """docs/DESIGN.md §3's "enough postings or fetch again" conditional edge.
    `fetch_attempts` is incremented once per `collect_and_dedupe` pass
    (including the first, pre-broaden one), so `<= MAX_FETCH_RETRIES` lets
    exactly `MAX_FETCH_RETRIES` broaden_plan calls happen before giving up and
    continuing anyway (collect_and_dedupe already logged why, in
    `assumptions`, when that happens)."""
    if len(state["postings"]) >= config.MIN_POSTINGS:
        return "compute_stats"
    if state["fetch_attempts"] <= config.MAX_FETCH_RETRIES:
        return "broaden_plan"
    return "compute_stats"


def render(state: AgentState) -> dict:
    """docs/DESIGN.md §3's final `render` node: terminal, no further state to
    change (`write_brief` already set `brief`). Deliberately does *not* write
    `brief.json`/`brief.md` to disk itself — this node has no concept of "the
    output directory for this run" (that's a caller concern: `cli.py` picks
    `runs/<timestamp>/`, a test picks a scratch dir, `app.py` might not write
    to disk at all). Callers that want files on disk call
    `render.save_brief(final_state["brief"], out_dir)` themselves once the
    graph reaches END (see `cli.py::save_run`), reusing exactly the same
    `render_brief()` Markdown this node's name refers to."""
    return {}


def build_graph(store: Optional[BaseStore] = None):
    """Compile the graph with a MemorySaver checkpointer so pause/resume works
    on a single `thread_id` across separate `.stream()`/`.invoke()` calls.

    `store` (Phase 6 extra, docs/DESIGN.md §6): a LangGraph `BaseStore` is a
    cross-thread key-value store, separate from the per-thread `MemorySaver`
    checkpointer above — it's how `nodes/intake.py` remembers a user's last
    country/currency *across* separate requests (separate `thread_id`s),
    which a checkpointer alone can't do (it's scoped to one thread_id).
    Defaults to a fresh `InMemoryStore()` when not given, so every existing
    caller (`cli.py`, every test, this function's own previous no-arg
    signature) keeps working unchanged — only `app.py` passes its own
    process-wide store explicitly, so prefs persist across Streamlit reruns.
    """
    if store is None:
        store = InMemoryStore()

    graph = StateGraph(AgentState)

    graph.add_node("intake", intake)
    graph.add_node("assess_clarity", assess_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("apply_clarify_default", apply_clarify_default)
    graph.add_node("plan_search", plan_search)

    # Phase 2 (search): agent<->tools search loop, dedupe, broaden.
    # Phase 3 (analysis) owns compute_stats/analyse_batch/merge_analysis
    # below; Phase 4 (brief) owns write_brief (nodes/brief.py) and the
    # `render` node defined just above.
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode([search_jobs]))
    graph.add_node("collect_and_dedupe", collect_and_dedupe)
    graph.add_node("broaden_plan", broaden_plan)
    graph.add_node("compute_stats", compute_stats)
    graph.add_node("analyse_batch", analyse_batch)
    graph.add_node("merge_analysis", merge_analysis)
    graph.add_node("write_brief", write_brief)
    graph.add_node("render", render)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_clarity,
        {"plan_search": "plan_search", "clarify": "clarify", "apply_clarify_default": "apply_clarify_default"},
    )
    graph.add_edge("clarify", "assess_clarity")
    graph.add_edge("apply_clarify_default", "plan_search")

    # agent<->tools loop (docs/DESIGN.md §3): agent decides what's left to search
    # (or stops), tools runs any search_jobs calls and loops back to agent.
    graph.add_edge("plan_search", "agent")
    graph.add_conditional_edges("agent", route_tool_calls, {"tools": "tools", "collect_and_dedupe": "collect_and_dedupe"})
    graph.add_edge("tools", "agent")

    # "Enough postings or fetch again" (docs/DESIGN.md §2): broaden_plan loops back
    # into the same agent<->tools loop with a wider plan, capped at
    # MAX_FETCH_RETRIES attempts (route_volume), then proceeds regardless.
    graph.add_conditional_edges(
        "collect_and_dedupe", route_volume, {"broaden_plan": "broaden_plan", "compute_stats": "compute_stats"}
    )
    graph.add_edge("broaden_plan", "agent")

    # Send-based fan-out (docs/DESIGN.md §3/§6 Phase 3): `fan_out` is a router, not
    # a node — it returns one Send("analyse_batch", {...}) per BATCH_SIZE
    # chunk of postings, so N postings cost ceil(N/BATCH_SIZE) LLM calls.
    graph.add_conditional_edges("compute_stats", fan_out, ["analyse_batch"])
    graph.add_edge("analyse_batch", "merge_analysis")
    graph.add_edge("merge_analysis", "write_brief")
    graph.add_edge("write_brief", "render")
    graph.add_edge("render", END)

    # MemorySaver checkpoints every field via msgpack by default, which only
    # knows plain JSON types; our own Pydantic models (HiringRequest etc.) need
    # to be explicitly allow-listed or every pause/resume logs a "deserializing
    # unregistered type" warning (and a future langgraph version would refuse
    # to resume at all). Safe here: MemorySaver is in-process, never untrusted
    # external data.
    serde = JsonPlusSerializer(
        allowed_msgpack_modules=[
            HiringRequest, ClarityCheck, QA, SearchPlan, Posting,
            MarketStats, SkillBatch, SkillCount,
            MarketBrief, Insight, Recommendations, Outlook, RunNotes,
        ]
    )
    return graph.compile(checkpointer=MemorySaver(serde=serde), store=store)
