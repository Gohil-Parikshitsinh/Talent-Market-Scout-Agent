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
   must never raise — a broken LLM degrades the *brief*, not the run.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage

from ..llm import structured
from ..prompts import BRIEF_RETRY_SUFFIX, BRIEF_SYSTEM_PROMPT, build_brief_evidence
from ..schemas import Insight, MarketBrief, Outlook, Recommendations, RunNotes, confidence_for
from ..state import AgentState, MarketStats, SkillCount

logger = logging.getLogger(__name__)

# Numbers that are *labels*, not data points (e.g. "P75", "last 7 days", "top
# 5 employers"), so the number-validation check below doesn't flag genuine,
# harmless references to them as "invented" just because they don't appear
# verbatim in MarketStats. Kept tiny and explicit so it can't quietly swallow
# a real invented number by being too generous.
_STRUCTURAL_LABEL_NUMBERS = {7.0, 25.0, 30.0, 50.0, 75.0, 100.0}

_NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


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
    """
    if stats is None or stats.n_relevant == 0:
        return {
            "n_relevant": 0, "pct_last_7d": 0.0, "employer_concentration_pct": 0.0,
            "salary_spread_ratio": None, "salary_disclosed_pct": 0.0,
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


def _n_for_insight(insight: Insight, stats: Optional[MarketStats], skills: list[SkillCount]) -> int:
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


def _overwrite_insight_evidence(
    insights: list[Insight], stats: Optional[MarketStats], skills: list[SkillCount]
) -> list[Insight]:
    """docs/DESIGN.md agent-file: "After generation, overwrite each insight's
    confidence + n with the code value." The LLM's own confidence/n_postings
    are never trusted past this point, by construction."""
    overwritten = []
    for insight in insights:
        n = _n_for_insight(insight, stats, skills)
        overwritten.append(insight.model_copy(update={"n_postings": n, "confidence": confidence_for(n)}))
    return overwritten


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


def _validate_insights(insights: list[Insight], valid: set[float]) -> Optional[str]:
    """Returns None if every number in every insight's text traces back to
    `valid` (within +/-1, for rounding - docs/DESIGN.md agent-file's own
    tolerance), else a human-readable error describing the first offender
    (fed back into the one allowed retry)."""
    for insight in insights:
        for raw in _NUMBER_RE.findall(insight.text):
            cleaned = raw.replace(",", "")
            try:
                n = float(cleaned)
            except ValueError:
                continue
            if _closest_distance(n, valid) > 1.0:
                return (
                    f"Insight ({insight.dimension}) text {insight.text!r} contains the number "
                    f"{raw!r}, which does not match (within +/-1) any number in the STATS/SKILLS/"
                    "OUTLOOK SIGNALS JSON you were given."
                )
    return None


# ---------------------------------------------------------------------------
# Deterministic template fallback (no LLM at all)
# ---------------------------------------------------------------------------


def _salary_band(stats: Optional[MarketStats]) -> str:
    if stats is not None and stats.salary_median is not None:
        return f"{stats.salary_p25:g}-{stats.salary_p75:g} {stats.currency}"
    return "insufficient data to report a salary band"


def _template_outlook(signals: dict) -> Outlook:
    """Same rubric as `prompts.OUTLOOK_RUBRIC`, applied directly in Python.
    Kept in sync by hand (two code paths, one rubric) since the fallback path
    has no LLM to read the prompt at all; documented here specifically so a
    future change to the rubric text is a reminder to update this too."""
    n_relevant = signals["n_relevant"]
    pct_7d = signals["pct_last_7d"]
    concentration = signals["employer_concentration_pct"]
    disclosed_pct = signals["salary_disclosed_pct"]
    if n_relevant >= 30 and pct_7d >= 15 and concentration < 50:
        level = "Favourable"
    elif n_relevant < 10 or concentration >= 70 or disclosed_pct < 10:
        level = "Hard to fill"
    else:
        level = "Competitive"
    reason = (
        f"{n_relevant} relevant postings, {pct_7d}% from the last 7 days, top-5 employers hold "
        f"{concentration}% of postings, and {disclosed_pct}% disclose pay."
    )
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
                    f"Disclosed salaries have a median of {stats.salary_median:g} {stats.currency} "
                    f"(P25-P75: {stats.salary_p25:g}-{stats.salary_p75:g}), based on {stats.salary_n} "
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
            f"Disclosed pay has a median of {stats.salary_median:g} {stats.currency}."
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


def _call_structured_brief(evidence_text: str, retry_error: Optional[str] = None):
    """One attempt at the structured-output call. Returns the MarketBrief, or
    None on any failure (missing runnable, bad invoke, wrong type) - the
    caller decides what to do next (retry or template), this never raises.
    """
    llm = structured(MarketBrief)
    if llm is None:
        return None
    system_text = BRIEF_SYSTEM_PROMPT
    if retry_error:
        system_text += BRIEF_RETRY_SUFFIX.format(error=retry_error)
    try:
        result = llm.invoke([SystemMessage(system_text), HumanMessage(evidence_text)])
    except Exception:
        logger.exception("write_brief: structured call failed")
        return None
    if not isinstance(result, MarketBrief):
        logger.warning("write_brief: structured call returned %r, expected MarketBrief", type(result))
        return None
    return result


def write_brief(state: AgentState) -> dict:
    """docs/DESIGN.md §3's `write_brief (structured output)` node.

    Flow: build evidence -> ask the LLM -> validate every number in its
    insights against that evidence -> on failure, retry once with the error
    -> on repeated failure (or no LLM at all), fall back to a deterministic
    template built straight from the same evidence. `run_notes` is always
    code-filled, never from the LLM (same for every path, including both
    LLM-written outcomes and the template).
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

    brief: Optional[MarketBrief] = _call_structured_brief(evidence_text)
    validation_error: Optional[str] = None
    if brief is not None:
        validation_error = _validate_insights(brief.insights, valid_numbers)

    if brief is None or validation_error is not None:
        if brief is not None and validation_error is not None:
            logger.warning("write_brief: validation failed (%s); retrying once", validation_error)
            brief = _call_structured_brief(evidence_text, retry_error=validation_error)
            if brief is not None:
                validation_error = _validate_insights(brief.insights, valid_numbers)

    if brief is None or validation_error is not None:
        if validation_error is not None:
            run_notes = run_notes.model_copy(
                update={"assumptions": run_notes.assumptions + [
                    "write_brief: LLM output failed number validation twice; used a deterministic "
                    "template brief instead."
                ]}
            )
        elif brief is None:
            run_notes = run_notes.model_copy(
                update={"assumptions": run_notes.assumptions + [
                    "write_brief: structured LLM call unavailable/failed; used a deterministic "
                    "template brief instead."
                ]}
            )
        brief = _template_brief(request.role, request.location, stats, skills, signals, run_notes)
        return {"brief": brief}

    brief = brief.model_copy(
        update={
            "insights": _overwrite_insight_evidence(brief.insights, stats, skills),
            "run_notes": run_notes,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    return {"brief": brief}
