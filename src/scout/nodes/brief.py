"""write_brief: the final structured-output call (docs/DESIGN.md §2: "Brief
produced through Pydantic structured output — never parsed from free text").

Three code-side guarantees this module exists to enforce, on top of whatever
a real Gemini call does:
1. `run_notes` is filled entirely from `AgentState` in code — never generated.
2. Every `Insight.confidence`/`n_postings` is overwritten with a code-computed
   value after generation — the LLM's own guess never survives.
3. Every number in an insight's `text` is validated against the evidence it
   was given; one retry with the validation error, then a deterministic
   template brief built straight from `MarketStats`/`SkillCount` if the LLM
   still can't produce something traceable (or fails outright). This node
   must never raise for an ordinary LLM failure — a broken LLM degrades the
   *brief*, not the run. The one deliberate exception is `QuotaExhaustedError`
   (every configured model is quota-exhausted): that propagates all the way
   up to `cli.py`/`app.py`, since there's no brief worth producing in that case.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from .. import config
from ..llm import ModelConfigError, QuotaExhaustedError, get_last_model_used, structured
from ..prompts import BRIEF_RETRY_SUFFIX, BRIEF_SYSTEM_PROMPT, build_brief_evidence
from ..render import format_money
from ..schemas import (
    BriefNarrative,
    Insight,
    MarketBrief,
    NarrativeInsight,
    Outlook,
    Recommendations,
    RunNotes,
    confidence_for,
)
from ..state import AgentState, MarketStats, SkillCount

logger = logging.getLogger(__name__)

# Numbers that are *labels*, not data points (e.g. "P75", "last 7 days", "top
# 5 employers"), so the number-validation check below doesn't flag genuine,
# harmless references to them as "invented" just because they don't appear
# verbatim in MarketStats. Kept tiny and explicit so it can't quietly swallow
# a real invented number by being too generous.
_STRUCTURAL_LABEL_NUMBERS = {7.0, 25.0, 30.0, 50.0, 75.0, 100.0}

_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")

# format_money's INR form ("₹15.25 LPA") prints lakhs, not the underlying annual
# rupee figure MarketStats actually holds - so a number found inside "<n> LPA"
# must be scaled back up (x100,000) before comparing against `valid`, and
# checked with a wider tolerance: LPA is rounded to 2 decimal places, which is
# only precise to the nearest ~1,000 rupees.
_LPA_RE = re.compile(r"(-?\d+\.?\d*)\s*LPA")
_LPA_TOLERANCE = 1000.0
_DEFAULT_TOLERANCE = 1.0


# ---------------------------------------------------------------------------
# Outlook signals (docs/DESIGN.md agent-file: "computed, passed to LLM")
# ---------------------------------------------------------------------------


def _outlook_signals(stats: Optional[MarketStats]) -> dict:
    """The handful of numbers the OUTLOOK_RUBRIC prompt reasons over. Computed
    here (never by the LLM) so "why" an outlook level was chosen is always
    traceable to a specific, auditable number.

    - employer_concentration_pct: top-5 employers' share of all relevant
      postings. High => a few employers dominate => likely a narrow/niche
      market => harder to fill (candidates and roles are concentrated).
    - salary_spread_ratio: P75/P25, a simple dispersion signal; None when
      salary stats are withheld (too little disclosure to say anything).
      Only used to influence the outlook once `salary_n >= 5` - too few
      disclosed figures make the spread noise, not signal.
    - salary_disclosed_pct: informational only here (how MANY postings
      disclosed pay) - this must never decide the outlook level itself (see
      OUTLOOK_RUBRIC); it only ever affects compensation *confidence*.
    """
    if stats is None or stats.n_relevant == 0:
        return {
            "n_relevant": 0, "pct_last_7d": 0.0, "employer_concentration_pct": 0.0,
            "salary_n": 0, "salary_spread_ratio": None, "salary_disclosed_pct": 0.0,
        }
    top5 = sum(e.count for e in stats.top_employers)
    concentration = round(100 * top5 / stats.n_relevant, 1) if stats.n_relevant else 0.0
    spread = None
    if stats.salary_p25 and stats.salary_p25 > 0 and stats.salary_p75 is not None:
        spread = round(stats.salary_p75 / stats.salary_p25, 2)
    return {
        "n_relevant": stats.n_relevant,
        "pct_last_7d": stats.pct_last_7d,
        "employer_concentration_pct": concentration,
        "salary_n": stats.salary_n,
        "salary_spread_ratio": spread,
        "salary_disclosed_pct": stats.salary_disclosed_pct,
    }


# ---------------------------------------------------------------------------
# Code-computed per-dimension evidence (agent-file: "Pre-compute an `evidence`
# dict per dimension (n, key numbers, suggested confidence) and pass it in")
# ---------------------------------------------------------------------------


def _dimension_evidence(stats: Optional[MarketStats], skills: list[SkillCount]) -> dict:
    n_relevant = stats.n_relevant if stats else 0
    salary_n = stats.salary_n if stats else 0
    top_skill_n = skills[0].n_postings if skills else 0
    return {
        "demand": {"n": n_relevant, "suggested_confidence": confidence_for(n_relevant)},
        "compensation": {"n": salary_n, "suggested_confidence": confidence_for(salary_n)},
        "skills": {"n": top_skill_n, "suggested_confidence": confidence_for(top_skill_n)},
    }


def _n_for_insight(insight: NarrativeInsight, stats: Optional[MarketStats], skills: list[SkillCount]) -> int:
    """Which real evidence count backs *this specific* insight. Demand and
    compensation insights always point at the same stat; skills insights
    differ per-insight (each is usually about one named skill), so we try to
    match the skill it names and fall back to the top skill otherwise."""
    if insight.dimension == "demand":
        return stats.n_relevant if stats else 0
    if insight.dimension == "compensation":
        return stats.salary_n if stats else 0
    # dimension == "skills": match by name appearing in the insight text.
    text_low = insight.text.lower()
    for s in skills:
        if s.name.lower() in text_low:
            return s.n_postings
    return skills[0].n_postings if skills else (stats.n_relevant if stats else 0)


def _assemble_insights(
    narrative_insights: list[NarrativeInsight], stats: Optional[MarketStats], skills: list[SkillCount]
) -> list[Insight]:
    """Build the full `Insight` list from the LLM's narrower `NarrativeInsight`
    list: `confidence`/`n_postings` are never asked of the model at all
    (`BriefNarrative` has no such fields) - they're computed fresh here from
    the real evidence, by construction never anything the LLM could get
    wrong (docs/DESIGN.md agent-file: "overwrite each insight's confidence + n
    with the code value")."""
    assembled = []
    for ni in narrative_insights:
        n = _n_for_insight(ni, stats, skills)
        assembled.append(Insight(dimension=ni.dimension, text=ni.text, n_postings=n, confidence=confidence_for(n)))
    return assembled


# ---------------------------------------------------------------------------
# Number validation
# ---------------------------------------------------------------------------


def _valid_numbers(stats: Optional[MarketStats], skills: list[SkillCount], signals: dict) -> set[float]:
    """Every number the LLM was actually shown (so every number it's allowed
    to repeat), plus the small structural label set above. Built fresh per
    call rather than cached: cheap, and avoids any risk of stale evidence
    from a previous run leaking into validation.
    """
    values: set[float] = set(_STRUCTURAL_LABEL_NUMBERS)
    if stats is not None:
        for v in (
            stats.n_relevant, stats.pct_last_7d, stats.pct_last_30d, stats.salary_n,
            stats.salary_disclosed_pct, stats.salary_median, stats.salary_p25, stats.salary_p75,
        ):
            if v is not None:
                values.add(float(v))
        for e in stats.top_employers:
            values.add(float(e.count))
    for s in skills:
        values.add(float(s.n_postings))
        values.add(float(s.pct))
    for v in signals.values():
        if isinstance(v, (int, float)):
            values.add(float(v))
    return values


def _closest_distance(n: float, valid: set[float]) -> float:
    if not valid:
        return float("inf")
    return min(abs(n - v) for v in valid)


def _validate_insights(insights: list[NarrativeInsight], valid: set[float]) -> Optional[str]:
    """Returns None if every number in every insight's text traces back to
    `valid` (within a small tolerance, for rounding - docs/DESIGN.md agent-file's
    own allowance), else a human-readable error describing the first offender
    (fed back into the one allowed retry).

    format_money's pre-formatted money strings must pass too: an "<n> LPA"
    figure is scaled back to its underlying annual rupee value before
    checking (with a wider tolerance, since LPA display rounds to 2 decimal
    places); a plain "$85,000"-style figure already matches the existing
    comma-stripping number regex, so it needs no special handling.
    """
    for insight in insights:
        text = insight.text
        lpa_spans: list[tuple[int, int]] = []
        for m in _LPA_RE.finditer(text):
            lpa_spans.append(m.span())
            n = float(m.group(1)) * 100_000
            if _closest_distance(n, valid) > _LPA_TOLERANCE:
                return (
                    f"Insight ({insight.dimension}) text {insight.text!r} contains the money figure "
                    f"{m.group(0)!r}, which does not match (within +/-{_LPA_TOLERANCE:g}) any number "
                    "in the STATS/SKILLS/OUTLOOK SIGNALS JSON you were given."
                )
        for m in _NUMBER_RE.finditer(text):
            if any(start <= m.start() < end for start, end in lpa_spans):
                continue  # already checked above as part of an "<n> LPA" figure
            cleaned = m.group().replace(",", "")
            try:
                n = float(cleaned)
            except ValueError:
                continue
            if _closest_distance(n, valid) > _DEFAULT_TOLERANCE:
                return (
                    f"Insight ({insight.dimension}) text {insight.text!r} contains the number "
                    f"{m.group()!r}, which does not match (within +/-{_DEFAULT_TOLERANCE:g}) any "
                    "number in the STATS/SKILLS/OUTLOOK SIGNALS JSON you were given."
                )
    return None


# ---------------------------------------------------------------------------
# Deterministic template fallback (no LLM at all)
# ---------------------------------------------------------------------------


def _salary_band(stats: Optional[MarketStats]) -> str:
    if stats is not None and stats.salary_median is not None:
        # " - " (spaced) rather than a bare hyphen: format_money's INR form
        # already ends in " LPA", so a bare "-" would run two formatted
        # figures together unreadably (e.g. "7.00 LPA-8.63 LPA").
        return f"{format_money(stats.salary_p25, stats.currency)} - {format_money(stats.salary_p75, stats.currency)}"
    return "insufficient data to report a salary band"


# A spread (P75/P25) at or above this, with enough disclosed pay to trust it
# (salary_n >= 5), means compensation varies wildly across postings - no
# settled market rate - which is itself a sign the role is hard to fill
# predictably. Chosen to be clearly beyond ordinary seniority-mix variation
# (a ratio under 2 is normal) without being so high it never fires.
_WIDE_SALARY_SPREAD = 2.5


def _template_outlook(signals: dict) -> Outlook:
    """Same rubric as `prompts.OUTLOOK_RUBRIC`, applied directly in Python.
    Kept in sync by hand (two code paths, one rubric) since the fallback path
    has no LLM to read the prompt at all; documented here specifically so a
    future change to the rubric text is a reminder to update this too.

    Decided ONLY from demand signals (volume/recency/concentration) and, once
    there's enough disclosed pay to trust it (salary_n >= 5), the pay spread.
    `salary_disclosed_pct` (how MANY postings disclosed pay) never decides
    this - it only affects the compensation insight's confidence elsewhere.
    """
    n_relevant = signals["n_relevant"]
    pct_7d = signals["pct_last_7d"]
    concentration = signals["employer_concentration_pct"]
    salary_n = signals.get("salary_n", 0)
    spread = signals.get("salary_spread_ratio")
    wide_spread = salary_n >= 5 and spread is not None and spread >= _WIDE_SALARY_SPREAD

    if n_relevant < 10 or concentration >= 70:
        level = "Hard to fill"
    elif n_relevant >= 30 and pct_7d >= 15 and concentration < 50 and not wide_spread:
        level = "Favourable"
    elif wide_spread:
        level = "Hard to fill"
    else:
        level = "Competitive"

    reason = f"{n_relevant} relevant postings, {pct_7d}% from the last 7 days, top-5 employers hold {concentration}% of postings"
    if wide_spread:
        reason += f", and disclosed pay spread (P75/P25) is {spread}x - no settled market rate."
    else:
        reason += "."
    return Outlook(level=level, reason=reason)


def _template_brief(
    request_role: str,
    request_location: str,
    stats: Optional[MarketStats],
    skills: list[SkillCount],
    signals: dict,
    run_notes: RunNotes,
) -> MarketBrief:
    """Deterministic, LLM-free brief straight from `MarketStats`/`SkillCount`.
    Used when the structured call fails outright or still can't pass number
    validation after one retry (docs/DESIGN.md §7: never crash a node for an
    external-call failure; degrade gracefully and say so).
    """
    n_relevant = stats.n_relevant if stats else 0
    pct_7d = stats.pct_last_7d if stats else 0.0

    insights = [
        Insight(
            dimension="demand",
            text=f"{n_relevant} relevant postings were found, with {pct_7d}% posted in the last 7 days (n={n_relevant}).",
            confidence=confidence_for(n_relevant),
            n_postings=n_relevant,
        ),
    ]
    if stats and stats.top_employers:
        top = stats.top_employers[0]
        insights.append(
            Insight(
                dimension="demand",
                text=(
                    f"The top employer, {top.name}, accounts for {top.count} of {n_relevant} "
                    f"postings (n={n_relevant})."
                ),
                confidence=confidence_for(n_relevant),
                n_postings=n_relevant,
            )
        )
    if stats and stats.salary_median is not None:
        insights.append(
            Insight(
                dimension="compensation",
                text=(
                    f"Disclosed salaries have a median of {format_money(stats.salary_median, stats.currency)} "
                    f"(P25-P75: {format_money(stats.salary_p25, stats.currency)}-"
                    f"{format_money(stats.salary_p75, stats.currency)}), based on {stats.salary_n} "
                    f"of {n_relevant} postings that disclosed pay (n={stats.salary_n})."
                ),
                confidence=confidence_for(stats.salary_n),
                n_postings=stats.salary_n,
            )
        )
    else:
        salary_n = stats.salary_n if stats else 0
        disclosed_pct = stats.salary_disclosed_pct if stats else 0.0
        insights.append(
            Insight(
                dimension="compensation",
                text=(
                    f"Only {salary_n} posting(s) ({disclosed_pct}%) disclosed employer-provided pay, "
                    f"too few to report a reliable salary band (n={salary_n})."
                ),
                confidence=confidence_for(salary_n),
                n_postings=salary_n,
            )
        )
    for s in skills[:3]:
        insights.append(
            Insight(
                dimension="skills",
                text=f"{s.name} was mentioned in {s.n_postings} postings ({s.pct}%) (n={s.n_postings}).",
                confidence=confidence_for(s.n_postings),
                n_postings=s.n_postings,
            )
        )
    if not skills:
        insights.append(
            Insight(
                dimension="skills",
                text=f"No skills could be extracted from the {n_relevant} postings analysed (n={n_relevant}).",
                confidence=confidence_for(0),
                n_postings=0,
            )
        )
    insights = insights[:7]
    while len(insights) < 4:
        insights.append(
            Insight(
                dimension="demand",
                text=f"{n_relevant} relevant postings underpin this brief (n={n_relevant}).",
                confidence=confidence_for(n_relevant),
                n_postings=n_relevant,
            )
        )

    summary = (
        f"{n_relevant} relevant postings were analysed for this role, with {pct_7d}% posted in "
        f"the last 7 days. "
        + (
            f"Disclosed pay has a median of {format_money(stats.salary_median, stats.currency)}."
            if stats and stats.salary_median is not None
            else "Too few postings disclosed pay to report a salary band."
        )
    )

    recommendations = Recommendations(
        job_title=request_role,
        salary_band=_salary_band(stats),
        top_skills=[s.name for s in skills[:5]],
    )

    return MarketBrief(
        role=request_role,
        location=request_location,
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        outlook=_template_outlook(signals),
        run_notes=run_notes,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


def _call_structured_narrative(evidence_text: str, retry_error: Optional[str] = None) -> Optional[BriefNarrative]:
    """One attempt at the structured-output call for the small `BriefNarrative`
    schema (see its docstring in schemas.py for why it's deliberately not the
    full `MarketBrief`). Returns None on any ordinary failure (missing
    runnable, bad invoke, wrong type) - the caller decides what to do next
    (retry or template). The one exception that IS allowed to propagate is
    `QuotaExhaustedError` (every model in `config.LLM_MODELS` is quota-
    exhausted) - there's no template worth falling back to for that; it's
    meant to stop the whole run, not just degrade this brief.

    Ordinary failures are logged as a single warning line, no traceback (full
    traceback only if `LOG_LEVEL=DEBUG`): an LLM misbehaving (bad output, or
    even a degenerate/runaway generation that raises once it hits `llm.py`'s
    `max_output_tokens` cap) is an expected, handled failure mode here, not a
    bug worth a stack trace in a normal run's logs.
    """
    llm = structured(BriefNarrative)
    if llm is None:
        return None
    system_text = BRIEF_SYSTEM_PROMPT
    if retry_error:
        system_text += BRIEF_RETRY_SUFFIX.format(error=retry_error)
    try:
        result = llm.invoke([SystemMessage(system_text), HumanMessage(evidence_text)])
    except (QuotaExhaustedError, ModelConfigError):
        raise
    except Exception as exc:
        logger.warning("write_brief: structured call failed (%s)", exc, exc_info=config.DEBUG_LOGS)
        return None
    if not isinstance(result, BriefNarrative):
        logger.warning("write_brief: structured call returned %r, expected BriefNarrative", type(result))
        return None
    return result


def write_brief(state: AgentState) -> dict:
    """docs/DESIGN.md §3's `write_brief (structured output)` node.

    Flow: build evidence -> ask the LLM for just the narrative/judgement
    fields (`BriefNarrative`) -> validate every number in its insights
    against that evidence -> on failure, log one quiet warning and retry once
    with the error -> on repeated failure (or no LLM at all), fall back to a
    deterministic template built straight from the same evidence. On
    success, assemble the full `MarketBrief` around the narrative in code:
    `recommendations`/`run_notes`/`generated_at` are always code-filled,
    never from the LLM, and each insight's `confidence`/`n_postings` are
    computed fresh rather than ever being something the LLM supplied.
    """
    request = state["request"]
    stats = state.get("stats")
    skills = state.get("skills", [])
    signals = _outlook_signals(stats)
    valid_numbers = _valid_numbers(stats, skills, signals)

    run_notes = RunNotes(
        questions_asked=state.get("qa_log", []),
        postings_analysed=len(state.get("postings", [])),
        fetch_attempts=state.get("fetch_attempts", 0),
        assumptions=list(state.get("assumptions", [])),
        errors=list(state.get("api_errors", [])),
    )

    evidence_text = build_brief_evidence(request, stats, skills, signals)

    narrative: Optional[BriefNarrative] = _call_structured_narrative(evidence_text)
    validation_error: Optional[str] = None
    if narrative is not None:
        validation_error = _validate_insights(narrative.insights, valid_numbers)

    if narrative is None or validation_error is not None:
        if narrative is not None and validation_error is not None:
            logger.warning("write_brief: LLM narrative failed validation (%s); retrying once", validation_error)
            narrative = _call_structured_narrative(evidence_text, retry_error=validation_error)
            if narrative is not None:
                validation_error = _validate_insights(narrative.insights, valid_numbers)

    # Whichever model actually answered (any LLM call this run, not just this
    # node's own) - surfaced for visibility into the fallback chain, None in
    # mock mode. Read once the narrative call (and its one retry) is done, so
    # it reflects this node's own attempt too, not just earlier nodes'.
    model_used = get_last_model_used()

    if narrative is None or validation_error is not None:
        if validation_error is not None:
            run_notes = run_notes.model_copy(
                update={
                    "assumptions": run_notes.assumptions + [
                        "LLM narrative failed validation; template brief used."
                    ],
                    "model_used": model_used,
                }
            )
        elif narrative is None:
            run_notes = run_notes.model_copy(
                update={
                    "assumptions": run_notes.assumptions + [
                        "write_brief: structured LLM call unavailable/failed; used a deterministic "
                        "template brief instead."
                    ],
                    "model_used": model_used,
                }
            )
        brief = _template_brief(request.role, request.location, stats, skills, signals, run_notes)
        return {"brief": brief}

    run_notes = run_notes.model_copy(update={"model_used": model_used})

    recommendations = Recommendations(
        job_title=narrative.recommended_title or request.role,
        salary_band=_salary_band(stats),
        top_skills=[s.name for s in skills[:5]],
    )
    brief = MarketBrief(
        role=request.role,
        location=request.location,
        summary=narrative.summary,
        insights=_assemble_insights(narrative.insights, stats, skills),
        recommendations=recommendations,
        outlook=Outlook(level=narrative.outlook_level, reason=narrative.outlook_reason),
        run_notes=run_notes,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    return {"brief": brief}
