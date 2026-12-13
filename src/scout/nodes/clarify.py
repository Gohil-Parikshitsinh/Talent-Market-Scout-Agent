"""assess_clarity + clarify: the human-in-the-loop pause at the heart of Phase 1.

assess_clarity asks "can we search on this?" (LLM/mock judgement -> ClarityCheck).
clarify is where we actually pause via `interrupt()`, then merge whatever the
user answered back into `request` so assess_clarity can re-check it on resume.
`route_clarity` (which decides whether to call clarify at all, and when to give
up and apply a default instead) lives in graph.py per docs/DESIGN.md §7 convention.
"""

import logging
import re
from typing import Optional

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


def _refine_role(original_role: str, answer: str) -> str:
    """Combine a role-clarifying answer with the original role word rather
    than blindly replacing it.

    - "Software" (role="Engineer") -> "Software Engineer": the answer
      doesn't mention the role word at all, so append it.
    - "Civil engineering" (role="Engineer") -> "Civil Engineer": "engineering"
      already contains "engineer" as a substring, so that word is
      normalised to the role's own spelling in place, not duplicated.
    - "Mechanical Engineer" (role="Engineer") -> "Mechanical Engineer"
      (unchanged): same rule, the word that already matches just gets
      replaced with itself.
    """
    role = original_role.strip()
    role_low = role.lower()
    words = answer.strip().split()
    if not words or not role_low:
        return answer.strip() or role

    replaced = False
    result: list[str] = []
    for w in words:
        bare = w.strip(".,;:!?")
        if bare and role_low in bare.lower():
            result.append(role)
            replaced = True
        else:
            result.append(w)

    if replaced:
        return " ".join(result)
    return f"{answer.strip()} {role}".strip()


# Country names/abbreviations commonly given as the trailing part of a
# location answer (e.g. "Austin, USA") - mapped straight to the Adzuna
# ISO-2 code so that word never ends up inside Adzuna's `where` parameter
# (docs/DESIGN.md §7: a country name is not a valid `where` value).
_COUNTRY_NAME_TO_CODE = {
    "usa": "us", "us": "us", "u.s.": "us", "u.s.a.": "us",
    "united states": "us", "united states of america": "us", "america": "us",
    "india": "in",
    "uk": "gb", "u.k.": "gb", "united kingdom": "gb", "great britain": "gb", "britain": "gb",
    "england": "gb", "scotland": "gb", "wales": "gb",
    "canada": "ca",
    "australia": "au",
    "germany": "de",
    "singapore": "sg",
}

# US state abbreviations/full names (e.g. "Austin, TX") - not a country, but
# unambiguously implies country="us" the same way "Austin, USA" does.
_US_STATES = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id", "il", "in", "ia",
    "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms", "mo", "mt", "ne", "nv", "nh", "nj",
    "nm", "ny", "nc", "nd", "oh", "ok", "or", "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt",
    "va", "wa", "wv", "wi", "wy", "dc",
    "alabama", "alaska", "arizona", "arkansas", "california", "colorado", "connecticut",
    "delaware", "florida", "georgia", "hawaii", "idaho", "illinois", "indiana", "iowa",
    "kansas", "kentucky", "louisiana", "maine", "maryland", "massachusetts", "michigan",
    "minnesota", "mississippi", "missouri", "montana", "nebraska", "nevada", "new hampshire",
    "new jersey", "new mexico", "new york", "north carolina", "north dakota", "ohio",
    "oklahoma", "oregon", "pennsylvania", "rhode island", "south carolina", "south dakota",
    "tennessee", "texas", "utah", "vermont", "virginia", "washington", "west virginia",
    "wisconsin", "wyoming", "district of columbia",
}


def _split_location_country(answer: str) -> tuple[str, Optional[str]]:
    """Split "Austin, USA" / "Austin, TX" into ("Austin", "us"). Only the
    segment after the LAST comma is checked against known country names/US
    states; an unrecognised trailing segment (e.g. "Austin, Travis County")
    is left alone rather than guessed at - returns (answer as given, None).
    """
    if "," not in answer:
        return answer.strip(), None
    city_part, _, trailing = answer.rpartition(",")
    city_part = city_part.strip()
    trailing_low = trailing.strip().lower()
    if not city_part or not trailing_low:
        return answer.strip(), None
    if trailing_low in _COUNTRY_NAME_TO_CODE:
        return city_part, _COUNTRY_NAME_TO_CODE[trailing_low]
    if trailing_low in _US_STATES:
        return city_part, "us"
    return answer.strip(), None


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
        if field == "role":
            updates["role"] = _refine_role(request.role, answer)
        elif field == "location":
            location, country_code = _split_location_country(answer)
            updates["location"] = location
            if country_code:
                # An explicit country fact from the same answer - never a
                # guess, only when the trailing segment was a recognised
                # country name/US state (see _split_location_country).
                updates["country"] = country_code
        else:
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
