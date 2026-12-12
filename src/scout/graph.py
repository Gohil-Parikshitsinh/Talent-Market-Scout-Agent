"""StateGraph wiring for the Talent Market Scout Agent.

Phase 1 wires START -> intake -> assess_clarity -> (clarify loop | default) ->
plan_search, then a chain of trivial pass-through stubs standing in for the
rest of the pipeline (CLAUDE.md §3 diagram), so the graph compiles end-to-end
and the overall shape is visible before Phase 2/3/4 fill each stub in.

Routers return string literals matching edge names (CLAUDE.md §7) and are the
only place allowed to decide "what happens next" — nodes never do.
"""

import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from . import config
from .nodes.clarify import assess_clarity, clarify
from .nodes.intake import intake
from .nodes.plan import plan_search
from .state import AgentState, ClarityCheck, HiringRequest, Posting, QA, SearchPlan

logger = logging.getLogger(__name__)


def apply_clarify_default(state: AgentState) -> dict:
    """Reached only when clarify_rounds has hit MAX_CLARIFY_ROUNDS and the
    request is still judged unclear: stop asking, proceed with the request as
    given, and say exactly what we assumed (CLAUDE.md's "say so in the brief"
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
# Downstream stubs (CLAUDE.md §3 diagram). Each name matches the diagram so
# Phase 2/3/4 owners can replace the function body (import their real node
# from tools.py/nodes/fetch.py/nodes/stats.py/etc.) without renaming edges
# here. They intentionally do nothing yet.
# ---------------------------------------------------------------------------


def agent_stub(state: AgentState) -> dict:
    """Placeholder for the LLM.bind_tools() <-> ToolNode loop (tools-engineer, Phase 2)."""
    return {}


def collect_and_dedupe_stub(state: AgentState) -> dict:
    """Placeholder for dedupe + relevance filtering (tools-engineer, Phase 2)."""
    return {}


def compute_stats_stub(state: AgentState) -> dict:
    """Placeholder for pure-Python MarketStats computation (analysis-engineer, Phase 3)."""
    return {}


def fan_out_analyse_stub(state: AgentState) -> dict:
    """Placeholder for the Send() fan-out into analyse_batch (analysis-engineer, Phase 3)."""
    return {}


def merge_analysis_stub(state: AgentState) -> dict:
    """Placeholder for merging SkillBatch results into SkillCount (analysis-engineer, Phase 3)."""
    return {}


def write_brief_stub(state: AgentState) -> dict:
    """Placeholder for the structured-output MarketBrief write-up (brief-writer, Phase 4)."""
    return {}


def render_stub(state: AgentState) -> dict:
    """Placeholder for MarketBrief -> brief.md rendering (brief-writer, Phase 4)."""
    return {}


def build_graph():
    """Compile the graph with a MemorySaver checkpointer so pause/resume works
    on a single `thread_id` across separate `.stream()`/`.invoke()` calls."""
    graph = StateGraph(AgentState)

    graph.add_node("intake", intake)
    graph.add_node("assess_clarity", assess_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("apply_clarify_default", apply_clarify_default)
    graph.add_node("plan_search", plan_search)

    # Downstream stubs — see note above.
    graph.add_node("agent", agent_stub)
    graph.add_node("collect_and_dedupe", collect_and_dedupe_stub)
    graph.add_node("compute_stats", compute_stats_stub)
    graph.add_node("fan_out_analyse", fan_out_analyse_stub)
    graph.add_node("merge_analysis", merge_analysis_stub)
    graph.add_node("write_brief", write_brief_stub)
    graph.add_node("render", render_stub)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_clarity,
        {"plan_search": "plan_search", "clarify": "clarify", "apply_clarify_default": "apply_clarify_default"},
    )
    graph.add_edge("clarify", "assess_clarity")
    graph.add_edge("apply_clarify_default", "plan_search")

    # Phase 2 replaces this straight edge with the real agent<->tools loop and
    # route_volume (enough postings? broaden and retry, or move on).
    graph.add_edge("plan_search", "agent")
    graph.add_edge("agent", "collect_and_dedupe")
    graph.add_edge("collect_and_dedupe", "compute_stats")
    graph.add_edge("compute_stats", "fan_out_analyse")
    graph.add_edge("fan_out_analyse", "merge_analysis")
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
        allowed_msgpack_modules=[HiringRequest, ClarityCheck, QA, SearchPlan, Posting]
    )
    return graph.compile(checkpointer=MemorySaver(serde=serde))
