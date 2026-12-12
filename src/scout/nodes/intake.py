"""intake: turn the user's free-text request into a structured `HiringRequest`.

Also responsible for seeding every other list/counter field in `AgentState` to
an empty value, so callers (cli.py, app.py, tests) only ever need to supply
`{"raw_input": "..."}` as the initial state — intake is always the first node
(START -> intake), so this is a safe, single place to do it.
"""

import logging

from ..llm import structured
from ..state import AgentState, HiringRequest

logger = logging.getLogger(__name__)


def intake(state: AgentState) -> dict:
    raw_input = state["raw_input"]
    llm = structured(HiringRequest)
    request = None
    if llm is not None:
        try:
            request = llm.invoke(raw_input)
        except Exception:
            # Never raise out of a node for an external-call failure (CLAUDE.md §7).
            logger.exception("intake: structured parse of raw_input failed")
            request = None

    if request is None:
        # Fallback so the graph can still proceed even if the model/mock is unavailable:
        # a naive comma split is a reasonable first guess at role/location.
        parts = [p.strip() for p in raw_input.split(",") if p.strip()]
        request = HiringRequest(
            role=parts[0] if parts else raw_input.strip(),
            location=", ".join(parts[1:]) if len(parts) > 1 else "",
        )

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
