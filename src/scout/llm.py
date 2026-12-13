"""LLM factory: the one place that knows whether we're talking to real Gemini
or a deterministic offline stand-in (docs/DESIGN.md §11 — no live calls except in
Phase 7, done by a human with real keys).

Everything downstream (nodes) only ever calls `structured(Model)` or
`bind_tools_with_fallback(tools)` (the agent<->tools search loop's one use of
tool-calling) and never imports `langchain_google_genai` directly, so the
mock/live switch stays in exactly one file. `get_llm()` still exists for the
rare caller that just needs *a* chat model (e.g. `scripts/check_keys.py`),
but returns only the first configured model, unchained — the two functions
above are what build the full `config.LLM_MODELS` fallback chain.

--------------------------------------------------------------------------
Quota-efficiency (free tier: ~20 requests/day/model)
--------------------------------------------------------------------------
`structured()`/`bind_tools_with_fallback()` build one bound/structured
runnable per model in `config.LLM_MODELS` and chain them with LangChain's
`.with_fallbacks()`: a 429 (or any other failure) on one model automatically
tries the next. If every model in the chain fails with a quota/429 error,
the chain raises `QuotaExhaustedError` instead of the raw underlying
exception — deliberately NOT caught by any node's own try/except (every node
re-raises it before its generic `except Exception` catch), so it propagates
all the way up to `cli.py`/`app.py`, which print one clean line and exit
instead of degrading node-by-node into a confusing, quota-less brief.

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
    bound = bind_tools_with_fallback([search_jobs])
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
from typing import Any, Callable, List, Literal, Optional, Union, get_args, get_origin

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
    pattern-match the same deterministic keyword list (`normalise.
    extract_keyword_skills`, shared with analyse_batch's own merge-in safety
    net) against the compact prompt text `nodes/analyse.py` builds (one
    "id=... | title=... | description=..." line per posting), so the mock
    pipeline exercises realistic-looking, deterministic skill extraction
    instead of always returning an empty batch (docs/DESIGN.md §11 / this
    file's module docstring: later phases may add their own
    `_SPECIAL_FILLERS` entry for more useful mock output)."""
    from .normalise import extract_keyword_skills

    line_re = re.compile(r"id=(\S+)\s*\|\s*title=(.*?)\s*\|\s*description=(.*)")

    items = []
    for line in raw_text.splitlines():
        m = line_re.match(line.strip())
        if not m:
            continue
        posting_id, title, description = m.groups()
        found = extract_keyword_skills(f"{title} {description}")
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


def _fill_brief_narrative(raw_text: str) -> dict:
    """write_brief()'s mock: parse the STATS/SKILLS/OUTLOOK SIGNALS JSON that
    `prompts.build_brief_evidence` embedded in the prompt, and compose a
    small, realistic `BriefNarrative` that actually *cites real evidence
    numbers* (rather than the generic empty-string/0/[] a schema with no
    special filler would get). This lets Phase 4's own number-validation
    check (`nodes/brief.py:_validate_narrative`) exercise a believable,
    normally-passing case offline, instead of only ever seeing content-free
    placeholders. `nodes/brief.py` assembles everything else (confidence,
    n_postings, salary_band, top_skills, run_notes, generated_at) in code
    straight after this, so this filler only needs to get the narrative
    fields — and the numbers inside them — right.

    Salary is deliberately mentioned via the literal `{salary_median}`
    placeholder token (never a number or `format_money` string), matching
    `BRIEF_SYSTEM_PROMPT` rule 3 exactly so the mock exercises the same
    placeholder-substitution path (`_substitute_salary_placeholders`) a real
    Gemini response does.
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

    insights = [
        {
            "dimension": "demand",
            "text": f"{n_relevant} relevant postings were found, with {pct_7d}% posted in the last 7 days (n={n_relevant}).",
        },
        {
            "dimension": "compensation",
            "text": (
                f"Disclosed salaries have a median of {{salary_median}}, based on "
                f"{salary_n} postings (n={salary_n})."
                if salary_median is not None
                else f"Only {salary_n} posting(s) disclosed pay, too few to report a salary band (n={salary_n})."
            ),
        },
    ]
    for s in skills[:2]:
        insights.append(
            {
                "dimension": "skills",
                "text": f"{s.get('name')} was mentioned in {s.get('n_postings')} postings ({s.get('pct')}%) (n={s.get('n_postings')}).",
            }
        )
    # No filler: unlike the old behaviour, never pad back up to a minimum of
    # 4 - a thin market (few/no skills extracted) just produces fewer,
    # all-distinct insights (docs/DESIGN.md §7: never invent/duplicate content).

    # Same rubric as prompts.OUTLOOK_RUBRIC / nodes/brief.py's _template_outlook:
    # demand signals only, plus pay spread once salary_n >= 5 - never decided
    # by salary_disclosed_pct (how MANY postings disclosed pay).
    top5_share = signals.get("employer_concentration_pct", 0) or 0
    spread = signals.get("salary_spread_ratio")
    wide_spread = salary_n >= 5 and spread is not None and spread >= 2.5
    if n_relevant < 10 or top5_share >= 70:
        level = "Hard to fill"
    elif n_relevant >= 30 and pct_7d >= 15 and top5_share < 50 and not wide_spread:
        level = "Favourable"
    elif wide_spread:
        level = "Hard to fill"
    else:
        level = "Competitive"

    # Deliberately NOT special-cased for n_relevant < 10 here: write_brief
    # always code-overwrites outlook.reason (and appends to summary) with the
    # exact "Directional only..." caveat in that case, regardless of what
    # this mock (or a real Gemini response) wrote - adding it here too would
    # just duplicate the sentence in the final brief.
    summary = (
        f"{n_relevant} relevant postings were found for {role} in {location}, with {pct_7d}% "
        f"posted in the last 7 days."
    )
    outlook_reason = f"n_relevant={n_relevant}, top-5 employer share={top5_share}%."

    return {
        "summary": summary,
        "insights": insights,
        "outlook_level": level,
        "outlook_reason": outlook_reason,
        "recommended_title": role,
    }


# Registry of per-schema heuristics; unregistered schemas fall through to
# `_generic_default` field-by-field (see module docstring).
_SPECIAL_FILLERS = {
    "HiringRequest": _fill_hiring_request,
    "ClarityCheck": _fill_clarity_check,
    "SearchPlan": _fill_search_plan,
    "SkillBatch": _fill_skill_batch,
    "BriefNarrative": _fill_brief_narrative,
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


class QuotaExhaustedError(RuntimeError):
    """Raised when every model in `config.LLM_MODELS` has returned a
    quota/429 error for the same call.

    Deliberately a distinct exception type, not folded into the generic
    "LLM call failed, degrade gracefully" path every node already handles:
    there's no point a node quietly falling back to a template/heuristic
    when the real reason is "the whole free tier's daily quota is spent" —
    that's worth stopping the run and saying so clearly, not hiding behind
    an otherwise-unexplained degraded brief. Every node re-raises this
    before its own generic `except Exception` catch, so it propagates all
    the way up to `cli.py`/`app.py`.
    """


def _hours_until_quota_reset() -> int:
    """Gemini's free-tier daily quota resets at midnight Pacific time (where
    Google's own usage dashboards report it) — a rough "try again in ~Xh"
    estimate for the user, not a guarantee."""
    from datetime import datetime, timedelta

    try:
        from zoneinfo import ZoneInfo

        now_pt = datetime.now(ZoneInfo("America/Los_Angeles"))
    except Exception:
        # No tzdata available (rare, some minimal Windows/container installs) -
        # fall back to naive UTC so this never crashes the quota-error path.
        now_pt = datetime.utcnow()
    tomorrow_midnight = (now_pt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    remaining_hours = (tomorrow_midnight - now_pt).total_seconds() / 3600
    return max(1, round(remaining_hours))


def quota_exhausted_message() -> str:
    """The one clean line `cli.py`/`app.py` show when `QuotaExhaustedError`
    propagates all the way up — no traceback, just this."""
    hours = _hours_until_quota_reset()
    return (
        f"⚠ Gemini free-tier quota used up for all configured models. Try again in ~{hours}h "
        "or add another model to LLM_MODELS."
    )


def _is_quota_error(exc: BaseException) -> bool:
    """Best-effort sniff for a 429/RESOURCE_EXHAUSTED response. Matched on
    the exception's class name + message text rather than a specific
    exception type: langchain-google-genai/google-genai have changed which
    concrete exception class they raise for this across versions, but the
    text ("429", "RESOURCE_EXHAUSTED", "quota") has stayed stable."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(s in text for s in ("429", "resourceexhausted", "resource_exhausted", "quota", "rate limit"))


class ModelConfigError(RuntimeError):
    """Raised for a configuration/model-availability problem that's hopeless
    to retry within this run: `LLM_MODELS` is empty/unset, or every model in
    the chain failed with a 404 (model doesn't exist), 401/403 (missing or
    invalid API key), or a similar unrecoverable auth/config error.

    Deliberately distinct from `QuotaExhaustedError` (a 429 is worth retrying
    tomorrow) and from an ordinary caught-and-degraded `Exception` (a
    transient failure worth falling back gracefully from): a bad model name
    or API key will never succeed no matter how many times this run retries
    it, so there's nothing to degrade to — every node re-raises this before
    its own generic `except Exception` catch, exactly like
    `QuotaExhaustedError`, so it propagates all the way up to
    `cli.py`/`app.py` and a brief is never produced from a run where no LLM
    call ever actually succeeded.
    """


def _is_model_config_error(exc: BaseException) -> bool:
    """Best-effort sniff for "this model doesn't exist" / "this API key is
    missing or bad" - unlike a 429 (worth retrying later) or an ordinary
    transient failure (worth degrading gracefully), this is a configuration
    mistake no retry within this run will fix."""
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        s in text
        for s in (
            "404", "not_found", "not found", "model not found",
            "401", "403", "permission_denied", "permissiondenied",
            "unauthenticated", "invalid api key", "api key not valid", "api_key_invalid",
        )
    )


def _short_reason(exc: BaseException) -> str:
    """First line of the exception's message, trimmed - a raw API error
    payload can be long multi-line JSON; the one clean line cli.py/app.py
    print only needs enough to say what went wrong."""
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return text if len(text) <= 160 else text[:160] + "…"


# Last model in `config.LLM_MODELS` that actually answered a live call
# (whichever one the fallback chain landed on) — surfaced in the brief's
# run notes (`nodes/brief.py:write_brief`) so a human can see which model in
# the chain is actually being used. None in mock mode, or before any live
# call has succeeded yet. A plain module global (not thread-local): this
# project's graph runs synchronously, one call at a time.
_last_model_used: Optional[str] = None


def get_last_model_used() -> Optional[str]:
    return _last_model_used


def _record_model_used(name: str) -> None:
    global _last_model_used
    _last_model_used = name


def _live_chat_models() -> list:
    """One `ChatGoogleGenerativeAI` per `config.LLM_MODELS` entry, in the
    configured priority order, sharing one rate limiter (paces calls overall;
    each model has its own independent free-tier quota, but there's no reason
    to hammer the API faster than this regardless of which one answers).

    Raises `ModelConfigError` immediately (before any API call) if
    `LLM_MODELS` is empty - there's no dead default model id to silently
    fall back to, so a human must configure at least one.
    """
    if not config.LLM_MODELS:
        raise ModelConfigError("Set LLM_MODELS in .env (e.g. gemini-3.5-flash,gemini-flash-latest)")

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.rate_limiters import InMemoryRateLimiter

    # Free-tier Gemini is rate-limited per-minute; ~1 request every 4s
    # with a small burst allowance keeps us comfortably under it.
    rate_limiter = InMemoryRateLimiter(
        requests_per_second=0.25,
        check_every_n_seconds=0.1,
        max_bucket_size=2,
    )
    # Not .with_retry() so bind_tools()/with_structured_output() stay
    # available on each model. max_output_tokens caps generation length so a
    # degenerate/runaway completion (observed once in live testing: Gemini
    # looping instead of terminating while filling out a big schema) can't
    # run forever - it hits this cap and returns instead of hanging
    # indefinitely.
    #
    # max_retries=0 deliberately: a 429 (quota exhausted) or 503 (overloaded)
    # on one model will not succeed by retrying that *same* model 2-3 more
    # times with backoff - it just burns several seconds confirming what a
    # single failed attempt already told us. `_chain_with_fallbacks`'s
    # `.with_fallbacks()` is the actual retry strategy here: move straight to
    # the next configured model instead, which might not be rate-limited at
    # all. (A model that keeps failing for a genuinely transient reason just
    # gets skipped this call; the next LLM call in the run tries it again
    # from the top of the chain.)
    return [
        ChatGoogleGenerativeAI(
            model=name,
            temperature=0,
            google_api_key=config.GOOGLE_API_KEY or None,
            rate_limiter=rate_limiter,
            max_retries=0,
            max_output_tokens=2048,
        )
        for name in config.LLM_MODELS
    ]


def _chain_with_fallbacks(bind: Callable[[Any], Runnable]) -> Runnable:
    """Shared machinery behind `structured()`/`bind_tools_with_fallback()`:
    apply `bind` (`lambda m: m.with_structured_output(cls)` or `lambda m:
    m.bind_tools(tools)`) to every model in `config.LLM_MODELS`, tag each one
    so a successful call records which model answered
    (`_record_model_used`), chain them in order with `.with_fallbacks()` (a
    429 or any other failure on one model moves to the next), and translates
    a chain where every model failed on quota into `QuotaExhaustedError`, or
    on a 404/401/403 config problem into `ModelConfigError`, instead of the
    raw underlying exception.
    """
    models = _live_chat_models()  # raises ModelConfigError if LLM_MODELS is empty

    def _tagged(name: str, runnable: Runnable) -> Runnable:
        def _invoke(x):
            result = runnable.invoke(x)
            _record_model_used(name)
            return result

        return RunnableLambda(_invoke)

    tagged = [_tagged(name, bind(m)) for name, m in zip(config.LLM_MODELS, models)]
    primary, *fallbacks = tagged
    chain = primary.with_fallbacks(fallbacks) if fallbacks else primary

    def _invoke_with_error_detection(x):
        try:
            return chain.invoke(x)
        except Exception as exc:
            if _is_quota_error(exc):
                raise QuotaExhaustedError(
                    "Gemini free-tier quota used up for all configured models "
                    f"({', '.join(config.LLM_MODELS)})."
                ) from exc
            if _is_model_config_error(exc):
                raise ModelConfigError(
                    f"⚠ Model '{config.LLM_MODELS[-1]}' not available: {_short_reason(exc)}. "
                    "Update LLM_MODELS in .env."
                ) from exc
            raise

    return RunnableLambda(_invoke_with_error_detection)


def get_llm():
    """Return *a* chat model, chosen once per call by `config.SCOUT_MODE`.

    Mock is the default (docs/DESIGN.md §11): no key, no network, fully
    deterministic. Live returns only the first configured model
    (`config.LLM_MODELS[0]`), unchained — nothing in this project calls
    `.invoke()` on the bare result of `get_llm()` in live mode (only
    `scripts/check_keys.py`'s sanity check does, deliberately against just
    one model). `structured()`/`bind_tools_with_fallback()` below are what
    build the full fallback chain across every configured model; use those
    instead of `get_llm().with_structured_output(...)`/`.bind_tools(...)`
    directly whenever quota-resilience matters.
    """
    if config.SCOUT_MODE == "live":
        return _live_chat_models()[0]  # raises ModelConfigError if LLM_MODELS is empty

    global _mock_singleton
    if _mock_singleton is None:
        _mock_singleton = MockChatModel()
    return _mock_singleton


def structured(model_cls: type[BaseModel]):
    """Structured-output runnable for `model_cls`. In live mode, chains
    `with_structured_output(model_cls)` across every model in
    `config.LLM_MODELS` with `.with_fallbacks()` (see `_chain_with_fallbacks`)
    so a 429 or any other failure on one model automatically moves to the
    next; raises `QuotaExhaustedError` only if every model in the chain fails
    on quota. Mock mode is unchanged: the single scripted mock model.

    Returns None if *building* the runnable itself fails (e.g. an
    incompatible schema) so the caller can fall back to a heuristic default —
    nodes still need their own try/except around `.invoke(...)` for runtime
    failures (bad model output, API errors, `QuotaExhaustedError`), since
    those can only happen once real input is supplied. The one exception:
    `QuotaExhaustedError`/`ModelConfigError` are re-raised here too, not
    swallowed - `_live_chat_models()` (called while *building* the chain, not
    just while invoking it) raises `ModelConfigError` immediately if
    `LLM_MODELS` is empty, and that must never be treated as "no LLM
    available this time, degrade gracefully".
    """
    try:
        if config.SCOUT_MODE == "live":
            return _chain_with_fallbacks(lambda m: m.with_structured_output(model_cls))
        return get_llm().with_structured_output(model_cls)
    except (QuotaExhaustedError, ModelConfigError):
        raise
    except Exception as exc:
        logger.warning(
            "structured(%s): failed to build structured-output runnable (%s)",
            getattr(model_cls, "__name__", model_cls),
            exc,
            exc_info=config.DEBUG_LOGS,
        )
        return None


def bind_tools_with_fallback(tools: list) -> Runnable:
    """`bind_tools(tools)`, chained across every model in `config.LLM_MODELS`
    with `.with_fallbacks()` exactly like `structured()` above (see
    `_chain_with_fallbacks`) — the agent<->tools search loop's one use of
    tool-calling needs the same 429-resilience. Mock mode returns the same
    single scripted model as before (`get_llm().bind_tools(tools)`);
    fallback chaining has no meaning for the deterministic mock.
    """
    if config.SCOUT_MODE == "live":
        return _chain_with_fallbacks(lambda m: m.bind_tools(tools))
    return get_llm().bind_tools(tools)
