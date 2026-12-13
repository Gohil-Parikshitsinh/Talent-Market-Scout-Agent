"""Unit tests for the routers in src/scout/graph.py.

Routers never mutate state (docs/DESIGN.md §7) and return a fixed set of string
literals matching edge names — these tests hand-build minimal `AgentState`-
shaped dicts (only the keys each router actually reads) and assert the exact
branch string, without building or invoking the full graph.
"""

from src.scout import config
from src.scout.graph import route_clarity, route_tool_calls, route_volume
from src.scout.state import ClarityCheck, Posting


def _posting(i: int) -> Posting:
    return Posting(
        id=f"p{i}", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p",
    )


# ---------------------------------------------------------------------------
# route_clarity: clear -> plan_search; unclear & rounds<cap -> clarify;
# unclear & rounds>=cap -> apply_clarify_default.
# ---------------------------------------------------------------------------


def test_route_clarity_clear_goes_to_plan_search():
    state = {"clarity": ClarityCheck(is_clear=True, questions=[], reason="specific enough"), "clarify_rounds": 0}
    assert route_clarity(state) == "plan_search"


def test_route_clarity_unclear_under_cap_goes_to_clarify():
    state = {
        "clarity": ClarityCheck(is_clear=False, questions=["Which city?"], reason="vague location"),
        "clarify_rounds": 0,
    }
    assert route_clarity(state) == "clarify"
    # Also true one round before the cap.
    state["clarify_rounds"] = config.MAX_CLARIFY_ROUNDS - 1
    assert route_clarity(state) == "clarify"


def test_route_clarity_unclear_at_cap_applies_default():
    state = {
        "clarity": ClarityCheck(is_clear=False, questions=["Which city?"], reason="still vague"),
        "clarify_rounds": config.MAX_CLARIFY_ROUNDS,
    }
    assert route_clarity(state) == "apply_clarify_default"


def test_route_clarity_no_clarity_yet_defers_to_rounds():
    """Before the first assess_clarity call, `clarity` is None — route_clarity
    must not crash, and should behave like "unclear" since there's no verdict."""
    state = {"clarity": None, "clarify_rounds": 0}
    assert route_clarity(state) == "clarify"


# ---------------------------------------------------------------------------
# route_tool_calls: keep looping while the last AIMessage has tool_calls.
# ---------------------------------------------------------------------------


def test_route_tool_calls_with_pending_calls_goes_to_tools():
    from langchain_core.messages import AIMessage

    state = {"messages": [AIMessage(content="", tool_calls=[
        {"name": "search_jobs", "args": {"what": "x", "where": "y", "country": "in"}, "id": "1"}
    ])]}
    assert route_tool_calls(state) == "tools"


def test_route_tool_calls_no_calls_goes_to_collect_and_dedupe():
    from langchain_core.messages import AIMessage

    state = {"messages": [AIMessage(content="done", tool_calls=[])]}
    assert route_tool_calls(state) == "collect_and_dedupe"


def test_route_tool_calls_empty_messages_goes_to_collect_and_dedupe():
    state = {"messages": []}
    assert route_tool_calls(state) == "collect_and_dedupe"


# ---------------------------------------------------------------------------
# route_volume: enough postings -> compute_stats; too few & attempts left ->
# broaden_plan; too few & attempts exhausted -> compute_stats anyway.
# ---------------------------------------------------------------------------


def test_route_volume_enough_postings_goes_to_compute_stats():
    state = {"postings": [_posting(i) for i in range(config.MIN_POSTINGS)], "fetch_attempts": 1}
    assert route_volume(state) == "compute_stats"


def test_route_volume_too_few_with_attempts_left_goes_to_broaden():
    state = {"postings": [_posting(1)], "fetch_attempts": 1}
    assert route_volume(state) == "broaden_plan"


def test_route_volume_too_few_attempts_exhausted_proceeds_anyway():
    state = {"postings": [_posting(1)], "fetch_attempts": config.MAX_FETCH_RETRIES + 1}
    assert route_volume(state) == "compute_stats"
