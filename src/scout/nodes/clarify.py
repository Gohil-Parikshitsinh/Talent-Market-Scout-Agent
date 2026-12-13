"""assess_clarity + clarify: the human-in-the-loop pause at the heart of Phase 1.

assess_clarity asks "can we search on this?" (LLM/mock judgement -> ClarityCheck).
clarify is where we actually pause via `interrupt()`, then merge whatever the
user answered back into `request` so assess_clarity can re-check it on resume.
`route_clarity` (which decides whether to call clarify at all, and when to give
up and apply a default instead) lives in graph.py per docs/DESIGN.md §7 convention.
"""

import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .. import config
from ..llm import ModelConfigError, QuotaExhaustedError, structured
from ..prompts import CLARITY_SYSTEM_PROMPT, INTAKE_SYSTEM_PROMPT
from ..state import AgentState, ClarityCheck, HiringRequest, QA

logger = logging.getLogger(__name__)

# Phrases (matched as whole words/phrases, not bare substrings, so e.g. "any"
# never matches inside "company") that carry no real information. If every
# answer in a clarify round is one of these, `request` is left unchanged on
# purpose: inventing a city or role from a non-answer would silently assume
# facts not in evidence (docs/DESIGN.md's core design rule), and would also
# defeat the "two vague answers -> default, don't loop forever" requirement
# by making the request look clear when it isn't.
_VAGUE_PHRASES = [
    "any", "not sure", "unsure", "idk", "i don't know", "i dont know", "na", "n/a",
    "whatever", "doesn't matter", "does not matter", "dont know", "don't know",
    "no preference", "all", "find what",
]
_VAGUE_PATTERNS = [re.compile(rf"\b{re.escape(p)}\b") for p in _VAGUE_PHRASES]


def _is_vague(answer: str) -> bool:
    low = answer.strip().lower()
    if not low:
        return True
    return any(p.search(low) for p in _VAGUE_PATTERNS)


def _route_question(question: str) -> str | None:
    """Which HiringRequest field a clarifying question is trying to resolve,
    or None if it doesn't match role/location/country at all.

    Simple keyword routing rather than another LLM call: assess_clarity only
    ever asks about role or location (CLARITY_SYSTEM_PROMPT forbids anything
    else), so matching on a handful of keywords is reliable and keeps this
    merge step cheap and deterministic. A question that matches none of these
    keywords is ignored outright, never defaulted onto `location` — a stray
    or malformed question must not silently overwrite geography.
    """
    q = question.lower()
    if "role" in q or "title" in q or "discipline" in q or "position" in q:
        return "role"
    # Checked before the bare "country" keyword: a combined question like
    # "which city (and country...)" is primarily a location question — the
    # answer is a city, and country gets re-derived from it afterwards.
    if "city" in q or "location" in q or "region" in q or "where" in q or "based" in q:
        return "location"
    if "countr" in q:
        return "country"
    return None


def _merge_answers(request: HiringRequest, pairs: list[tuple[str, str]]) -> HiringRequest:
    """Apply non-vague, routable answers directly to their field, then
    re-derive the rest from the (possibly updated) role+location the same way
    intake() does — but let direct answers win over that re-derivation, and
    never let the re-derivation clear a country we already know."""
    updates: dict[str, str] = {}
    for question, answer in pairs:
        if _is_vague(answer):
            continue
        field = _route_question(question)
        if field is None:
            continue  # question wasn't about role/location/country; nothing to apply
        updates[field] = answer.strip()

    if not updates:
        return request  # nothing usable came back; route_clarity's round cap handles the rest

    merged = request.model_copy(update=updates)

    llm = structured(HiringRequest)
    reparsed = None
    if llm is not None:
        try:
            reparsed = llm.invoke(
                [
                    SystemMessage(content=INTAKE_SYSTEM_PROMPT),
                    HumanMessage(content=f"{merged.role}, {merged.location}"),
                ]
            )
        except (QuotaExhaustedError, ModelConfigError):
            raise
        except Exception as exc:
            logger.warning("clarify: structured re-parse of merged answers failed (%s)", exc, exc_info=config.DEBUG_LOGS)
            reparsed = None

    if reparsed is None:
        return merged

    # Direct answers always win; the re-parse only backfills fields we didn't
    # get an explicit answer for (e.g. country inferred from the new city).
    # Country is never cleared: an explicit country answer wins, otherwise the
    # re-parse's country wins only if it actually found one, otherwise we keep
    # whatever country `merged` already had (docs/DESIGN.md §7: never silently
    # lose a known fact).
    explicit_overrides = {k: v for k, v in updates.items() if k in ("seniority", "work_mode")}
    country = updates.get("country") or reparsed.country or merged.country
    return reparsed.model_copy(
        update={
            "role": merged.role,
            "location": merged.location,
            "country": country,
            **explicit_overrides,
        }
    )


def assess_clarity(state: AgentState) -> dict:
    request = state["request"]
    context = (
        f"role={request.role}; location={request.location}; "
        f"country={request.country or ''}; seniority={request.seniority or ''}"
    )
    llm = structured(ClarityCheck)
    clarity = None
    if llm is not None:
        try:
            clarity = llm.invoke([SystemMessage(content=CLARITY_SYSTEM_PROMPT), HumanMessage(content=context)])
        except (QuotaExhaustedError, ModelConfigError):
            raise
        except Exception as exc:
            logger.warning("assess_clarity: structured call failed (%s)", exc, exc_info=config.DEBUG_LOGS)
            clarity = None

    if clarity is None:
        # Fail open: if we can't judge clarity at all, don't block the user
        # forever on a plumbing failure — proceed with what we have.
        clarity = ClarityCheck(is_clear=True, questions=[], reason="clarity check unavailable; proceeding as given")

    return {"clarity": clarity}


def clarify(state: AgentState) -> dict:
    questions = state["clarity"].questions if state.get("clarity") else []

    # Pause here; the caller (cli.py/app.py) resumes with Command(resume=answers).
    answers = interrupt({"questions": questions})

    if isinstance(answers, dict):
        pairs = [(q, str(answers.get(q, ""))) for q in questions]
    elif isinstance(answers, (list, tuple)):
        pairs = list(zip(questions, [str(a) for a in answers]))
    else:
        # Defensive fallback in case a caller resumes with a single bare value.
        pairs = [(q, str(answers)) for q in questions]

    updated_request = _merge_answers(state["request"], pairs)
    qa_log = state["qa_log"] + [QA(question=q, answer=a) for q, a in pairs]

    return {
        "request": updated_request,
        "qa_log": qa_log,
        "clarify_rounds": state["clarify_rounds"] + 1,
    }
