"""plan_search: turn the (now-clear-enough) HiringRequest into a SearchPlan.

Phase 2's search module consumes `state["plan"]` to drive the agent<->tools
loop and owns `broaden_plan` (widening location/recency on a thin market); this
node only produces the *first* plan.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from .. import config
from ..llm import ModelConfigError, QuotaExhaustedError, structured
from ..prompts import PLAN_SYSTEM_PROMPT
from ..state import AgentState, SearchPlan

logger = logging.getLogger(__name__)


def plan_search(state: AgentState) -> dict:
    request = state["request"]
    context = (
        f"role={request.role}; location={request.location}; "
        f"country={request.country or ''}; seniority={request.seniority or ''}"
    )
    llm = structured(SearchPlan)
    plan = None
    if llm is not None:
        try:
            plan = llm.invoke([SystemMessage(content=PLAN_SYSTEM_PROMPT), HumanMessage(content=context)])
        except (QuotaExhaustedError, ModelConfigError):
            raise
        except Exception as exc:
            logger.warning("plan_search: structured call failed (%s)", exc, exc_info=config.DEBUG_LOGS)
            plan = None

    if plan is None:
        # Fallback: a single-variant plan on the request as given is still a
        # valid (if less thorough) starting point for Phase 2's fetch loop.
        plan = SearchPlan(
            title_variants=[request.role],
            country=request.country or config.ADZUNA_COUNTRY,
            where=request.location,
            max_days_old=30,
            target_n=100,
        )

    return {"plan": plan}
