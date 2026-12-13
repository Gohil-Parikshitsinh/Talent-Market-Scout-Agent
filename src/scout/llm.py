"""LLM factory: the one place that knows whether we're talking to real Gemini
or a deterministic offline stand-in (docs/DESIGN.md §11 — no live calls except in
Phase 7, done by a human with real keys).

Everything downstream (nodes) only ever calls `get_llm()` or `structured(Model)`
and never imports `langchain_google_genai` directly, so the mock/live switch
stays in exactly one file.

--------------------------------------------------------------------------
Mock structured-output contract (how `with_structured_output` fakes a model)
--------------------------------------------------------------------------
Nodes build a plain-text "context" (the content of the last HumanMessage, or a
bare string passed to `.invoke(...)`) and call `structured(SomeModel).invoke(context)`.
In mock mode this is answered by `_fill_structured`, which:
  1. Looks up `SomeModel.__name__` in `_SPECIAL_FILLERS`. `HiringRequest`,
     `ClarityCheck` and `SearchPlan` have small deterministic heuristics here
     (see those functions) so Phase 1's clarify pause/resume behaves sensibly
     offline.
  2. For any field the special filler didn't set (and for any Pydantic model
     with no special filler at all — e.g. schemas Phase 3/4 haven't written
     yet), falls back to a *generic* type-appropriate default (`""`, `0`,
     `False`, `[]`, `None` for Optional, first option for Literal, ...), via
     `_generic_default`. This is what keeps the mock from breaking when later
     phases add new `with_structured_output(NewModel)` calls: it never raises
     for an unrecognised schema, it just returns something structurally valid
     and uninteresting. Later-phase owners are free to either add their own
     entry to `_SPECIAL_FILLERS`, or bypass this entirely and monkeypatch
     `get_llm`/`structured` directly in their own unit tests — whichever is
     easier for their node.

--------------------------------------------------------------------------
Mock tool-calling contract (for search module, Phase 2)
--------------------------------------------------------------------------
`bind_tools([...])` returns a cloned mock model that, on `.invoke(messages)`,
pops the next scripted batch of tool calls off the module-level `TOOL_SCRIPT`
queue and returns them as `AIMessage.tool_calls`. Usage from Phase 2 code
(or its tests):

    from scout.llm import TOOL_SCRIPT

    TOOL_SCRIPT.push([
        {"name": "search_jobs", "args": {"what": "data analyst", "where": "Bangalore"}, "id": "call_1"},
    ])
    bound = get_llm().bind_tools([search_jobs])
    ai_msg = bound.invoke(messages)          # ai_msg.tool_calls == the pushed list
    # Queue is FIFO; push one batch per expected agent turn. When the queue is
    # empty, .invoke() returns an AIMessage with tool_calls=[] — the signal the
    # ToolNode/agent loop should use to stop calling tools.
    TOOL_SCRIPT.clear()                      # reset between tests/runs
"""

from __future__ import annotations

import json
import logging
import re
import types as _types
from typing import Any, List, Literal, Optional, Union, get_args, get_origin

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, PrivateAttr, ValidationError

from . import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Scripted tool calls (Phase 2 hook) — see module docstring.
# ---------------------------------------------------------------------------
class _ToolScript:
    """FIFO queue of scripted tool-call batches for the mock model's bind_tools path."""

    def __init__(self) -> None:
        self._queue: list[list[dict]] = []

    def push(self, tool_calls: list[dict]) -> None:
        self._queue.append(tool_calls)

    def pop(self) -> list[dict]:
        return self._queue.pop(0) if self._queue else []

    def clear(self) -> None:
        self._queue.clear()


TOOL_SCRIPT = _ToolScript()


# ---------------------------------------------------------------------------
# Deterministic heuristics used by the mock's special fillers. Kept here
# (rather than in nodes/) because they exist purely to stand in for what a
# real Gemini call would infer — intake/clarify/plan nodes don't know or care
# whether a real model or this heuristic produced the result.
# ---------------------------------------------------------------------------

# Substring (lowercased) -> ISO-2 country code. Deliberately small; good enough
# to make the two documented sample requests behave correctly offline.
_COUNTRY_KEYWORDS = {
    "bangalore": "in", "bengaluru": "in", "mumbai": "in", "delhi": "in", "new delhi": "in",
    "hyderabad": "in", "pune": "in", "chennai": "in", "kolkata": "in", "gurgaon": "in",
    "gurugram": "in", "noida": "in", "india": "in",
    "austin": "us", "texas": "us", "new york": "us", "california": "us", "san francisco": "us",
    "seattle": "us", "chicago": "us", "boston": "us", "usa": "us", "united states": "us",
    "london": "gb", "manchester": "gb", "england": "gb", "united kingdom": "gb", "uk": "gb",
    "toronto": "ca", "vancouver": "ca", "canada": "ca",
    "sydney": "au", "melbourne": "au", "australia": "au",
    "berlin": "de", "germany": "de",
    "singapore": "sg",
}
_CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "de": "EUR", "sg": "SGD",
}

# Bare, single-word role families that span wildly different sub-disciplines
# ("Engineer" could mean Software/Civil/Mechanical/...). docs/DESIGN.md's
# assess_clarity example.
AMBIGUOUS_ROLES = {"engineer", "developer", "manager", "analyst", "consultant"}

# Region/state-level places rather than a specific city — docs/DESIGN.md's
# "Texas (state) vs city" example.
AMBIGUOUS_LOCATIONS = {
    "texas", "california", "karnataka", "maharashtra", "england", "scotland",
    "ontario", "new south wales", "bavaria", "usa", "united states", "india",
    "uk", "united kingdom",
}

_SENIORITY_WORDS = [
    "intern", "junior", "jr", "mid", "senior", "sr", "staff", "principal", "lead", "director", "head",
]
_WORK_MODE_WORDS = ["remote", "hybrid", "onsite", "on-site", "in-office", "in office"]


def _find_word(words: list[str], text_low: str) -> Optional[str]:
    for w in words:
        if re.search(rf"\b{re.escape(w)}\b", text_low):
            return w
    return None


def infer_country(text: str) -> Optional[str]:
    """Best-effort ISO-2 country guess from free text; shared by intake and the mock."""
    low = text.lower()
    for kw, code in _COUNTRY_KEYWORDS.items():
        if kw in low:
            return code
    return None


def _parse_kv(text: str) -> dict:
    """Parse 'key=value; key2=value2' (and newline-separated) context strings
    that assess_clarity/plan_search build from the current HiringRequest."""
    result: dict[str, str] = {}
    for chunk in re.split(r"[;\n]", text):
        if "=" not in chunk:
            continue
        key, _, value = chunk.partition("=")
        result[key.strip()] = value.strip()
    return result


def _fill_hiring_request(raw_text: str) -> dict:
    """intake()'s re-parse of 'Role, Location[, more location]' free text."""
    parts = [p.strip() for p in raw_text.split(",") if p.strip()]
    role = parts[0] if parts else raw_text.strip()
    location = ", ".join(parts[1:]) if len(parts) > 1 else ""
    low = raw_text.lower()
    country = infer_country(raw_text)
    return {
        "role": role,
        "location": location,
        "country": country,
        "seniority": _find_word(_SENIORITY_WORDS, low),
        "work_mode": _find_word(_WORK_MODE_WORDS, low),
        "currency": _CURRENCY_BY_COUNTRY.get(country) if country else None,
    }


def _fill_clarity_check(raw_text: str) -> dict:
    """assess_clarity()'s heuristic, applied to a 'role=..; location=..; country=..' context.

    Mirrors CLARITY_SYSTEM_PROMPT's rule: only ever ask about role or location
    (never seniority/skills/work mode/etc.), and a missing/non-inferable
    country is folded into the *location* question rather than a separate
    third question — we only ever ask about two things.
    """
    kv = _parse_kv(raw_text)
    role = kv.get("role", "")
    location = kv.get("location", "")
    country = kv.get("country", "") or None
    role_low = role.strip().lower()
    location_low = location.strip().lower()

    role_ambiguous = role_low in AMBIGUOUS_ROLES
    country_missing = not country and not infer_country(location)
    location_ambiguous = (not location_low) or (location_low in AMBIGUOUS_LOCATIONS) or country_missing

    reasons = []
    questions = []
    if role_ambiguous:
        reasons.append(f"'{role}' spans many sub-disciplines")
        questions.append(
            f"Which specific {role.strip() or 'role'} discipline/title do you mean "
            "(e.g. Software, Civil, Mechanical)?"
        )
    if location_ambiguous:
        if not location_low or location_low in AMBIGUOUS_LOCATIONS:
            reasons.append(f"'{location or '(none given)'}' is a region, not a specific city")
        else:
            reasons.append(f"country isn't inferable from '{location}'")
        questions.append(
            f"Which specific city (and country, if not obvious) in {location or 'the target region'} "
            "should we focus on?"
        )

    return {
        "is_clear": not questions,
        "questions": questions[:3],
        "reason": "; ".join(reasons) if reasons else "role and location are specific enough to search on",
    }


def _fill_skill_batch(raw_text: str) -> dict:
    """analyse_batch()'s heuristic: a real Gemini call would read each
    posting's title+description and extract skill mentions; offline we
    pattern-match a fixed keyword list against the same compact prompt text
    `nodes/analyse.py` builds (one "id=... | title=... | description=..."
    line per posting), so the mock pipeline exercises realistic-looking,
    deterministic skill extraction instead of always returning an empty
    batch (docs/DESIGN.md §11 / this file's module docstring: later phases may
    add their own `_SPECIAL_FILLERS` entry for more useful mock output)."""
    from .normalise import SKILL_ALIASES

    # Longest-first so e.g. "power bi" matches before a hypothetical shorter
    # substring would, and so multi-word aliases aren't shadowed by a prefix.
    keywords = sorted(set(SKILL_ALIASES.keys()), key=len, reverse=True)
    line_re = re.compile(r"id=(\S+)\s*\|\s*title=(.*?)\s*\|\s*description=(.*)")

    items = []
    for line in raw_text.splitlines():
        m = line_re.match(line.strip())
        if not m:
            continue
        posting_id, title, description = m.groups()
        text_low = f"{title} {description}".lower()
        found: list[str] = []
        for kw in keywords:
            if kw in found:
                continue
            if re.search(rf"\b{re.escape(kw)}\b", text_low):
                found.append(kw)
        items.append({"posting_id": posting_id, "skills": found})
    return {"items": items}


def _fill_search_plan(raw_text: str) -> dict:
    """plan_search()'s heuristic, applied to the same 'role=..; location=..' context."""
    kv = _parse_kv(raw_text)
    role = kv.get("role", "").strip()
    location = kv.get("location", "").strip()
    country = kv.get("country", "").strip() or config.ADZUNA_COUNTRY
    seniority = kv.get("seniority", "").strip()

    candidates = [role]
    if seniority:
        candidates.append(f"{seniority} {role}".strip())
    candidates.append(f"{role} jobs".strip())

    variants: list[str] = []
    for c in candidates:
        if c and c not in variants:
            variants.append(c)
    variants = variants[:4] or ["jobs"]

    return {
        "title_variants": variants,
        "country": country,
        "where": location,
        "max_days_old": 30,
        "target_n": 100,
    }


_BRIEF_EVIDENCE_MARKER = "STATS/SKILLS/OUTLOOK SIGNALS JSON:\n"


def _fill_market_brief(raw_text: str) -> dict:
    """write_brief()'s mock: parse the STATS/SKILLS/OUTLOOK SIGNALS JSON that
    `prompts.build_brief_evidence` embedded in the prompt, and compose a
    small, realistic `MarketBrief` that actually *cites real evidence
    numbers* (rather than the generic empty-string/0/[] a schema with no
    special filler would get). This lets Phase 4's own number-validation
    check (`nodes/brief.py:_validate_insights`) exercise a believable,
    normally-passing case offline, instead of only ever seeing content-free
    placeholders. `nodes/brief.py` overwrites `confidence`/`n_postings`/
    `run_notes`/`generated_at` afterwards regardless, so this filler doesn't
    need to get those exactly right — only non-invented numbers in `text`.
    """
    idx = raw_text.find(_BRIEF_EVIDENCE_MARKER)
    if idx == -1:
        return {}
    try:
        payload = json.loads(raw_text[idx + len(_BRIEF_EVIDENCE_MARKER):])
    except (ValueError, TypeError):
        return {}

    stats = payload.get("stats", {}) or {}
    skills = payload.get("skills", []) or []
    signals = payload.get("outlook_signals", {}) or {}
    role = payload.get("role", "") or ""
    location = payload.get("location", "") or ""

    n_relevant = stats.get("n_relevant", 0) or 0
    pct_7d = stats.get("pct_last_7d", 0.0) or 0.0
    salary_n = stats.get("salary_n", 0) or 0
    salary_median = stats.get("salary_median")
    currency = stats.get("currency")

    insights = [
        {
            "dimension": "demand",
            "text": f"{n_relevant} relevant postings were found, with {pct_7d}% posted in the last 7 days (n={n_relevant}).",
            "confidence": "High",
            "n_postings": n_relevant,
        },
        {
            "dimension": "compensation",
            "text": (
                f"Disclosed salaries have a median of {salary_median} {currency}, based on "
                f"{salary_n} postings (n={salary_n})."
                if salary_median is not None
                else f"Only {salary_n} posting(s) disclosed pay, too few to report a salary band (n={salary_n})."
            ),
            "confidence": "Medium",
            "n_postings": salary_n,
        },
    ]
    for s in skills[:2]:
        insights.append(
            {
                "dimension": "skills",
                "text": f"{s.get('name')} was mentioned in {s.get('n_postings')} postings ({s.get('pct')}%) (n={s.get('n_postings')}).",
                "confidence": "Medium",
                "n_postings": s.get("n_postings", 0),
            }
        )
    while len(insights) < 4:
        insights.append(
            {
                "dimension": "demand",
                "text": f"{n_relevant} relevant postings underpin this brief (n={n_relevant}).",
                "confidence": "Low",
                "n_postings": n_relevant,
            }
        )

    salary_band = (
        f"{stats.get('salary_p25')}-{stats.get('salary_p75')} {currency}"
        if salary_median is not None
        else "insufficient data to report a salary band"
    )
    top5_share = signals.get("employer_concentration_pct", 0) or 0
    disclosed_pct = stats.get("salary_disclosed_pct", 0) or 0
    if n_relevant >= 30 and pct_7d >= 15 and top5_share < 50:
        level = "Favourable"
    elif n_relevant < 10 or top5_share >= 70 or disclosed_pct < 10:
        level = "Hard to fill"
    else:
        level = "Competitive"

    return {
        "role": role,
        "location": location,
        "summary": (
            f"{n_relevant} relevant postings were found for {role} in {location}, with {pct_7d}% "
            f"posted in the last 7 days."
        ),
        "insights": insights,
        "recommendations": {
            "job_title": role,
            "salary_band": salary_band,
            "top_skills": [s.get("name") for s in skills[:5]],
        },
        "outlook": {
            "level": level,
            "reason": f"n_relevant={n_relevant}, top-5 employer share={top5_share}%.",
        },
        "generated_at": "2026-01-01T00:00:00+00:00",
    }


# Registry of per-schema heuristics; unregistered schemas fall through to
# `_generic_default` field-by-field (see module docstring).
_SPECIAL_FILLERS = {
    "HiringRequest": _fill_hiring_request,
    "ClarityCheck": _fill_clarity_check,
    "SearchPlan": _fill_search_plan,
    "SkillBatch": _fill_skill_batch,
    "MarketBrief": _fill_market_brief,
}


def _default_for_type(annotation: Any) -> Any:
    """Type-appropriate, content-free default for a field whose meaning we
    don't understand (no entry in `_SPECIAL_FILLERS`). None for Optional is
    deliberate: it's always valid and never asserts a fact we didn't derive."""
    origin = get_origin(annotation)
    if origin is Union or origin is getattr(_types, "UnionType", None):
        args = get_args(annotation)
        if type(None) in args:
            return None
        return _default_for_type(args[0]) if args else None
    if origin is Literal:
        args = get_args(annotation)
        return args[0] if args else None
    if origin in (list, List):
        return []
    if origin is dict:
        return {}
    if annotation is str:
        return ""
    if annotation is int:
        return 0
    if annotation is float:
        return 0.0
    if annotation is bool:
        return False
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return {n: _default_for_type(f.annotation) for n, f in annotation.model_fields.items()}
    return None


def _last_human_text(messages: Any) -> str:
    """Extract the text a node meant as the model's input, whether it passed
    a bare string or a list of BaseMessage (mirrors how a real chat model
    would read a prompt)."""
    if isinstance(messages, str):
        return messages
    msgs = messages if isinstance(messages, (list, tuple)) else getattr(messages, "messages", None)
    if not isinstance(msgs, (list, tuple)):
        return str(messages)
    humans = [m for m in msgs if isinstance(m, HumanMessage)]
    target = humans[-1] if humans else (msgs[-1] if msgs else None)
    content = getattr(target, "content", target)
    return content if isinstance(content, str) else str(content)


def _fill_structured(model_cls: type[BaseModel], messages: Any) -> BaseModel:
    raw_text = _last_human_text(messages)
    special = _SPECIAL_FILLERS.get(model_cls.__name__)
    values: dict = special(raw_text) if special else {}
    for name, field in model_cls.model_fields.items():
        if name not in values:
            values[name] = _default_for_type(field.annotation)
    try:
        return model_cls(**values)
    except ValidationError:
        logger.warning(
            "mock structured output for %s produced invalid values %r; using generic-only fallback",
            model_cls.__name__,
            values,
        )
        return model_cls(**{n: _default_for_type(f.annotation) for n, f in model_cls.model_fields.items()})


class MockChatModel(BaseChatModel):
    """Deterministic, offline stand-in for ChatGoogleGenerativeAI (SCOUT_MODE != 'live').

    Never calls a network. Supports exactly the surface the rest of the app
    uses: plain `.invoke`, `.bind_tools(...)` (scripted via TOOL_SCRIPT), and
    `.with_structured_output(SomeModel)` (filled via `_fill_structured`).
    """

    _bound_tools: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scout-mock-chat-model"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self._bound_tools:
            tool_calls = TOOL_SCRIPT.pop()
            ai_message = AIMessage(content="", tool_calls=tool_calls)
        else:
            ai_message = AIMessage(
                content="[mock] plain chat invoke has no scripted response; "
                "use with_structured_output(...) or bind_tools(...) + TOOL_SCRIPT"
            )
        return ChatResult(generations=[ChatGeneration(message=ai_message)])

    def bind_tools(self, tools, *, tool_choice=None, **kwargs) -> Runnable:
        clone = MockChatModel()
        clone._bound_tools = list(tools)
        return clone

    def with_structured_output(self, schema, **kwargs) -> Runnable:
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError("MockChatModel.with_structured_output expects a Pydantic BaseModel subclass")
        return RunnableLambda(lambda messages: _fill_structured(schema, messages))


_mock_singleton: Optional[MockChatModel] = None


def get_llm():
    """Return the chat model to use, chosen once per call by `config.SCOUT_MODE`.

    Mock is the default (docs/DESIGN.md §11): no key, no network, fully
    deterministic. Live wraps ChatGoogleGenerativeAI with an InMemoryRateLimiter
    sized for the Gemini free tier plus retry, and is only ever exercised by a
    human running Phase 7 with real keys.
    """
    if config.SCOUT_MODE == "live":
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.rate_limiters import InMemoryRateLimiter

        # Free-tier Gemini is rate-limited per-minute; ~1 request every 4s
        # with a small burst allowance keeps us comfortably under it.
        rate_limiter = InMemoryRateLimiter(
            requests_per_second=0.25,
            check_every_n_seconds=0.1,
            max_bucket_size=2,
        )
                # Return the raw chat model (not .with_retry()) so bind_tools() and
        # with_structured_output() stay available; retries come from max_retries.
        return ChatGoogleGenerativeAI(
            model=config.LLM_MODEL,
            temperature=0,
            google_api_key=config.GOOGLE_API_KEY or None,
            rate_limiter=rate_limiter,
            max_retries=3,
        )

    global _mock_singleton
    if _mock_singleton is None:
        _mock_singleton = MockChatModel()
    return _mock_singleton


def structured(model_cls: type[BaseModel]):
    """`get_llm().with_structured_output(model_cls)`, retried in live mode.

    Returns None if *building* the structured-output runnable itself fails
    (e.g. an incompatible schema) so the caller can fall back to a heuristic
    default — nodes still need their own try/except around `.invoke(...)`
    for runtime failures (bad model output, API errors), since those can only
    happen once real input is supplied.
    """
    try:
        llm = get_llm()
        runnable = llm.with_structured_output(model_cls)
        if config.SCOUT_MODE == "live":
            runnable = runnable.with_retry(stop_after_attempt=3)
        return runnable
    except Exception:
        logger.exception(
            "structured(%s): failed to build structured-output runnable",
            getattr(model_cls, "__name__", model_cls),
        )
        return None
