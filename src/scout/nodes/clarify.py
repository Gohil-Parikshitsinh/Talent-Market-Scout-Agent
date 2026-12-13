"""assess_clarity + clarify: the human-in-the-loop pause at the heart of Phase 1.

assess_clarity asks "can we search on this?" (LLM/mock judgement -> ClarityCheck).
clarify is where we actually pause via `interrupt()`, then merge whatever the
user answered back into `request` so assess_clarity can re-check it on resume.
`route_clarity` (which decides whether to call clarify at all, and when to give
up and apply a default instead) lives in graph.py per docs/DESIGN.md §7 convention.
"""

import logging

from langgraph.types import interrupt

from ..llm import structured
from ..state import AgentState, ClarityCheck, HiringRequest, QA

logger = logging.getLogger(__name__)

# Answers that carry no real information. If every answer in a clarify round
# is one of these, `request` is left unchanged on purpose: inventing a city or
# role from a non-answer would silently assume facts not in evidence
# (docs/DESIGN.md's core design rule), and would also defeat the "two vague answers
# -> default, don't loop forever" requirement by making the request look clear
# when it isn't.
_VAGUE_ANSWERS = {
    "", "any", "any city", "any country", "not sure", "unsure", "idk",
    "i don't know", "i dont know", "na", "n/a", "whatever",
    "doesn't matter", "does not matter", "dont know", "don't know", "no preference",
}


def _is_vague(answer: str) -> bool:
    return answer.strip().lower() in _VAGUE_ANSWERS


def _route_question(question: str) -> str:
    """Which HiringRequest field a clarifying question is trying to resolve.

    Simple keyword routing rather than another LLM call: assess_clarity wrote
    these questions from a small fixed template (see llm._fill_clarity_check /
    a live model's own phrasing), so matching on a handful of keywords is
    reliable and keeps this merge step cheap and deterministic.
    """
    q = question.lower()
    if "countr" in q:
        return "country"
    if "remote" in q or "hybrid" in q or "work mode" in q or "onsite" in q:
        return "work_mode"
    if "senior" in q or "level" in q:
        return "seniority"
    if "role" in q or "title" in q or "discipline" in q or "position" in q:
        return "role"
    return "location"  # most ambiguity in this app is geography ("Texas" -> which city)


def _merge_answers(request: HiringRequest, pairs: list[tuple[str, str]]) -> HiringRequest:
    """Apply non-vague answers directly to their routed field, then re-derive
    country/seniority/work_mode/currency from the (possibly updated) role+location
    the same way intake() does — but let direct answers win over that re-derivation."""
    updates: dict[str, str] = {}
    for question, answer in pairs:
        if _is_vague(answer):
            continue
        updates[_route_question(question)] = answer.strip()

    if not updates:
        return request  # nothing usable came back; route_clarity's round cap handles the rest

    merged = request.model_copy(update=updates)

    llm = structured(HiringRequest)
    reparsed = None
    if llm is not None:
        try:
            reparsed = llm.invoke(f"{merged.role}, {merged.location}")
        except Exception:
            logger.exception("clarify: structured re-parse of merged answers failed")
            reparsed = None

    if reparsed is None:
        return merged

    # Direct answers always win; the re-parse only backfills fields we didn't
    # get an explicit answer for (e.g. country inferred from the new city).
    explicit_overrides = {k: v for k, v in updates.items() if k in ("country", "seniority", "work_mode")}
    return reparsed.model_copy(update={"role": merged.role, "location": merged.location, **explicit_overrides})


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
            clarity = llm.invoke(context)
        except Exception:
            logger.exception("assess_clarity: structured call failed")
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
