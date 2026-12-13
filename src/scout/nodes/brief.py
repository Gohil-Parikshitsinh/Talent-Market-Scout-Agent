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
from ..tools import get_cached_adzuna_stats

logger = logging.getLogger(__name__)

# Numbers that are *labels*, not data points (e.g. "P75", "last 7 days", "top
# 5 employers"), so the number-validation check below doesn't flag genuine,
# harmless references to them as "invented" just because they don't appear
# verbatim in MarketStats. Kept tiny and explicit so it can't quietly swallow
# a real invented number by being too generous.
_STRUCTURAL_LABEL_NUMBERS = {5.0, 7.0, 25.0, 30.0, 50.0, 75.0, 100.0}

# A leading "-" only counts as a minus sign when it ISN'T directly glued onto
# a preceding letter - "top-5"/"P25-P75"/"COVID-19" are hyphenated labels, not
# negative numbers, and the naive `-?\d...` this used to be parsed "top-5" as
# the number -5.0 (never valid against any real evidence, a false-positive
# validation failure). A hyphen after a digit, space, or string start is still
# a real minus sign (e.g. "-19 postings" or "P25-P75" do not need this - the
# digit immediately after the hyphen there is a separate match anyway).
_NUMBER_RE = re.compile(r"(?<![A-Za-z])-\d[\d,]*\.?\d*|\d[\d,]*\.?\d*")
_DEFAULT_TOLERANCE = 1.0

# The LLM never writes a salary figure itself any more (a live run once saw
# Gemini degenerate into an endless whitespace loop trying to reproduce a
# formatted money string like "₹15.25 LPA") - it writes one of these literal
# placeholder tokens instead, and `_substitute_salary_placeholders` replaces
# it with the real `format_money(...)` value (or "not enough disclosed
# salaries") after validation passes. `_PLACEHOLDER_RE` is used two ways:
# stripped out before the general number check below (so the token itself
# never looks like an invented number), and as the one allowed way to
# mention pay at all (see `_validate_narrative`'s raw-salary-figure check).
_PLACEHOLDER_NAMES = ("salary_median", "salary_p25", "salary_p75", "salary_band")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(_PLACEHOLDER_NAMES) + r")\}")

# How close a number in the LLM's text has to be to a *raw* salary_median/
# p25/p75 value to count as "wrote the salary figure directly instead of
# using the placeholder" - tight, since these are compared against the exact
# unrounded float MarketStats holds (no formatting-rounding to allow for).
_SALARY_FIGURE_TOLERANCE = 1.0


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


def _raw_salary_values(stats: Optional[MarketStats]) -> set[float]:
    """The exact raw salary numbers the LLM must NEVER print directly - these
    only ever reach the brief via a `{salary_median}`/`{salary_p25}`/
    `{salary_p75}`/`{salary_band}` placeholder, substituted in code after
    validation passes (`_substitute_salary_placeholders`)."""
    if stats is None:
        return set()
    return {v for v in (stats.salary_median, stats.salary_p25, stats.salary_p75) if v is not None}


def _find_raw_salary_leak(text: str, raw_salary_values: set[float]) -> Optional[str]:
    """Returns the matched substring if `text` (placeholder tokens already
    stripped) contains a number matching one of `raw_salary_values` - i.e.
    the LLM wrote a salary figure directly instead of using the placeholder
    token it was told to use - else None."""
    for m in _NUMBER_RE.finditer(text):
        cleaned = m.group().replace(",", "")
        try:
            n = float(cleaned)
        except ValueError:
            continue
        if any(abs(n - v) <= _SALARY_FIGURE_TOLERANCE for v in raw_salary_values):
            return m.group()
    return None


def _validate_insights(insights: list[NarrativeInsight], valid: set[float], raw_salary_values: set[float]) -> Optional[str]:
    """Returns None if every number in every insight's text either is a
    salary placeholder token (stripped before checking) or traces back to
    `valid` (within a small tolerance, for rounding - docs/DESIGN.md agent-file's
    own allowance), else a human-readable error describing the first offender
    (fed back into the one allowed retry). Separately rejects any number that
    matches a *raw* salary figure directly, even one that's technically in
    `valid` - those may ONLY be written via the placeholder token, never the
    number itself (that's the whole point of the placeholder contract).
    """
    for insight in insights:
        text = _PLACEHOLDER_RE.sub("", insight.text)
        leaked = _find_raw_salary_leak(text, raw_salary_values)
        if leaked is not None:
            return (
                f"Insight ({insight.dimension}) text {insight.text!r} writes a raw salary figure "
                f"({leaked!r}) directly - use a {{salary_median}}/{{salary_p25}}/{{salary_p75}}/"
                "{salary_band} placeholder instead, never the number itself."
            )
        for m in _NUMBER_RE.finditer(text):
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


def _validate_narrative(narrative: BriefNarrative, valid: set[float], raw_salary_values: set[float]) -> Optional[str]:
    """Validates `summary` (just the raw-salary-figure-leak check - its
    numbers aren't otherwise individually cited/traceable the way an
    insight's are) and every insight (the full check above)."""
    summary_text = _PLACEHOLDER_RE.sub("", narrative.summary)
    leaked = _find_raw_salary_leak(summary_text, raw_salary_values)
    if leaked is not None:
        return (
            f"summary {narrative.summary!r} writes a raw salary figure ({leaked!r}) directly - use "
            "a {salary_median}/{salary_p25}/{salary_p75}/{salary_band} placeholder instead, never "
            "the number itself."
        )
    return _validate_insights(narrative.insights, valid, raw_salary_values)


# ---------------------------------------------------------------------------
# Salary placeholder substitution (post-validation, pre-assembly)
# ---------------------------------------------------------------------------


def _salary_placeholder_values(stats: Optional[MarketStats]) -> dict[str, str]:
    """The real text each `{salary_median}`/`{salary_p25}`/`{salary_p75}`/
    `{salary_band}` placeholder token is replaced with, once validation has
    confirmed the LLM used the token rather than writing a number itself.
    "not enough disclosed salaries" whenever there isn't enough data to
    report salary stats at all (`stats.salary_median is None`) - matching
    every placeholder, not just `{salary_band}`, so the LLM's choice of
    which token to use doesn't matter."""
    if stats is None or stats.salary_median is None:
        return {name: "not enough disclosed salaries" for name in _PLACEHOLDER_NAMES}
    return {
        "salary_median": format_money(stats.salary_median, stats.currency),
        "salary_p25": format_money(stats.salary_p25, stats.currency),
        "salary_p75": format_money(stats.salary_p75, stats.currency),
        "salary_band": _salary_band(stats),
    }


def _substitute_salary_placeholders(text: str, values: dict[str, str]) -> str:
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], text)


# A sentence is split off at each ".", "!" or "?" followed by whitespace (or
# the end of the string) - good enough for the LLM's own short, plain-prose
# sentences; doesn't need to handle abbreviations or decimals since neither
# appears in this brief's prose (numbers are placeholder tokens, not digits).
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Matches a `{salary_band}` token together with a short connecting phrase
# immediately before it (", with a salary band of", " and the band is", ...),
# so removing a duplicate mention doesn't leave a dangling "and"/comma behind.
# Falls back to just the bare token (see `_dedupe_salary_band_phrase`) for
# phrasing this doesn't happen to match.
_BAND_PHRASE_RE = re.compile(
    r"[,;]?\s*(?:and\s+)?(?:with\s+)?(?:the\s+)?(?:a\s+)?salary\s+band\s+(?:is|of)?\s*\{salary_band\}",
    re.IGNORECASE,
)
_BARE_BAND_TOKEN_RE = re.compile(r"[,;]?\s*(?:and|with)?\s*\{salary_band\}", re.IGNORECASE)


def _dedupe_salary_band_phrase(text: str) -> str:
    """Deterministic backstop for `BRIEF_SYSTEM_PROMPT` rule 3's "use EITHER
    the {salary_p25}/{salary_p75} range OR {salary_band}, never both in one
    sentence": if the LLM does write both anyway, strip the redundant
    {salary_band} mention (and its immediate connecting phrase) out of any
    sentence that already states the range via {salary_p25}/{salary_p75} -
    rather than failing validation/retrying over what's a phrasing
    redundancy, not an invented or incorrect number.
    """
    sentences = _SENTENCE_SPLIT_RE.split(text)
    cleaned_sentences = []
    for sentence in sentences:
        has_range = "{salary_p25}" in sentence or "{salary_p75}" in sentence
        has_band = "{salary_band}" in sentence
        if has_range and has_band:
            sentence = _BAND_PHRASE_RE.sub("", sentence)
            sentence = _BARE_BAND_TOKEN_RE.sub("", sentence)
            sentence = re.sub(r"\s{2,}", " ", sentence)
            sentence = re.sub(r"\s+([.!?,;])", r"\1", sentence).strip()
        cleaned_sentences.append(sentence)
    return " ".join(cleaned_sentences)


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


# Below this many relevant postings, every number in the brief is still
# real (never invented), but too thin a sample to call a *reliable* read on
# the market - the outlook/summary must say so plainly rather than stating
# a level/number with the same unqualified confidence as a 60-posting run.
_LOW_DATA_THRESHOLD = 10


def _low_data_caveat(n_relevant: int) -> str:
    return f"Directional only: just {n_relevant} posting(s) found, too few to judge reliably."


def _dedupe_by_text(items: list) -> list:
    """Drop any item whose `.text` exactly duplicates an earlier one's,
    keeping the first occurrence - works for both `NarrativeInsight` and
    `Insight` (both just need a `.text` attribute). Replaces the old
    "pad with repeated filler text up to 4" behaviour entirely: a thin
    market now just produces fewer, all-distinct insights instead of
    duplicates (docs/DESIGN.md §7: never invent/duplicate content)."""
    seen: set[str] = set()
    deduped = []
    for item in items:
        key = item.text.strip()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


# A spread (P75/P25) at or above this, with enough disclosed pay to trust it
# (salary_n >= 5), means compensation varies wildly across postings - employers
# paying a premium at the top of the range to win out over everyone else
# bidding for the same scarce candidates - which is itself a sign the role is
# hard to fill predictably. Chosen to be clearly beyond ordinary seniority-mix
# variation (a ratio under 2 is normal) without being so high it never fires.
_WIDE_SALARY_SPREAD = 2.5

# Demand-volume thresholds for the outlook rubric below. Adzuna only ever
# tells us how many postings an employer placed (demand), never how many
# candidates are actually available (supply) - so a HIGH number of postings
# does not mean "lots of candidates, easy fill", it means "lots of employers
# all fishing in the same small candidate pool at once", which is harder to
# fill, not easier. See README's "Design decisions" for the same note.
_VERY_HIGH_DEMAND_N = 150
_VERY_HIGH_DEMAND_RECENT_PCT = 40.0
_SOLID_DEMAND_N = 40
_SOLID_DEMAND_RECENT_PCT = 25.0
# Employer concentration (top-5 share) below this means many different
# employers are posting for the role, not just a couple - i.e. several
# employers actively competing for the same candidates, the "many employers
# chasing the same profile" signal the Competitive level names explicitly.
_LOW_CONCENTRATION_PCT = 50.0


def _template_outlook(signals: dict) -> Outlook:
    """Same rubric as `prompts.OUTLOOK_RUBRIC`, applied directly in Python.
    Kept in sync by hand (two code paths, one rubric) since the fallback path
    has no LLM to read the prompt at all; documented here specifically so a
    future change to the rubric text is a reminder to update this too.

    Decided ONLY from demand signals (volume/recency/concentration) and, once
    there's enough disclosed pay to trust it (salary_n >= 5), the pay spread.
    `salary_disclosed_pct` (how MANY postings disclosed pay) never decides
    this - it only affects the compensation insight's confidence elsewhere.

    Demand is read as *pressure on the hiring manager*, not as a sign of
    abundant candidates (Adzuna has no talent-supply data at all - every
    signal here is "how many postings/employers", never "how many people
    could do this job"): the MORE postings/employers chasing the same
    profile, the HARDER it is to fill, not easier.
    """
    n_relevant = signals["n_relevant"]
    pct_7d = signals["pct_last_7d"]
    concentration = signals["employer_concentration_pct"]
    salary_n = signals.get("salary_n", 0)
    spread = signals.get("salary_spread_ratio")
    wide_spread_premium_pay = salary_n >= 5 and spread is not None and spread >= _WIDE_SALARY_SPREAD

    very_high_demand = n_relevant >= _VERY_HIGH_DEMAND_N and pct_7d >= _VERY_HIGH_DEMAND_RECENT_PCT
    solid_demand = n_relevant >= _SOLID_DEMAND_N or pct_7d >= _SOLID_DEMAND_RECENT_PCT
    low_concentration = concentration < _LOW_CONCENTRATION_PCT
    modest_demand = n_relevant < _SOLID_DEMAND_N and pct_7d < _SOLID_DEMAND_RECENT_PCT

    if very_high_demand or wide_spread_premium_pay:
        level = "Hard to fill"
    elif solid_demand and low_concentration:
        level = "Competitive"
    elif modest_demand:
        level = "Favourable"
    else:
        # Solid (or very-high-adjacent) demand, but NOT low_concentration: a
        # handful of employers dominate an already in-demand niche - the
        # clearest "hard to fill" case this signal set can describe.
        level = "Hard to fill"

    if n_relevant < _LOW_DATA_THRESHOLD:
        # Still one of the levels decided above, same as any other run - just
        # honest that it's not a reliable read on this little data, instead
        # of stating it with the same confidence a 60-posting run would get.
        reason = _low_data_caveat(n_relevant)
    elif very_high_demand:
        reason = (
            f"{n_relevant} relevant postings, {pct_7d}% from the last 7 days - very high demand "
            "means many employers competing for the same candidates at once."
        )
    elif wide_spread_premium_pay:
        reason = (
            f"Disclosed pay spread (P75/P25) is {spread}x across {salary_n} postings - "
            "employers paying a premium to compete for scarce candidates, with no settled market rate."
        )
    elif level == "Competitive":
        reason = (
            f"{n_relevant} relevant postings, {pct_7d}% from the last 7 days, with top-5 employers "
            f"holding only {concentration}% - solid demand spread across many employers competing "
            "for the same profile."
        )
    elif level == "Favourable":
        reason = (
            f"Only {n_relevant} relevant postings, {pct_7d}% from the last 7 days - modest demand "
            "means less competition from other employers chasing the same profile."
        )
    else:
        reason = (
            f"{n_relevant} relevant postings, {pct_7d}% from the last 7 days, but top-5 employers "
            f"hold {concentration}% of postings - a concentrated, in-demand niche."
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
    # No filler: dedupe (never duplicate the same text twice), then cap at 7 -
    # never padded back up to a minimum of 4. A thin market just produces
    # fewer, all-distinct insights instead.
    insights = _dedupe_by_text(insights)[:7]

    summary = (
        f"{n_relevant} relevant postings were analysed for this role, with {pct_7d}% posted in "
        f"the last 7 days. "
        + (
            f"Disclosed pay has a median of {format_money(stats.salary_median, stats.currency)}."
            if stats and stats.salary_median is not None
            else "Too few postings disclosed pay to report a salary band."
        )
    )
    if n_relevant < _LOW_DATA_THRESHOLD:
        summary = f"{summary.rstrip()} {_low_data_caveat(n_relevant)}"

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


def _run_id_from_config(cfg) -> str:
    """Mirrors tools._run_id_from_config/nodes/fetch.py's own copy: the
    graph's thread_id doubles as the Adzuna call/cache-hit tally's key."""
    if not cfg:
        return "default"
    return (cfg.get("configurable") or {}).get("thread_id") or "default"


def write_brief(state: AgentState, config=None) -> dict:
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
    raw_salary_values = _raw_salary_values(stats)

    assumptions = list(state.get("assumptions", []))
    adzuna_stats = get_cached_adzuna_stats(_run_id_from_config(config))
    if adzuna_stats["calls"]:
        assumptions.append(f"Adzuna: {adzuna_stats['calls']} calls, {adzuna_stats['cache_hits']} from cache")

    run_notes = RunNotes(
        questions_asked=state.get("qa_log", []),
        postings_analysed=len(state.get("postings", [])),
        fetch_attempts=state.get("fetch_attempts", 0),
        assumptions=assumptions,
        errors=list(state.get("api_errors", [])),
    )

    evidence_text = build_brief_evidence(request, stats, skills, signals)

    narrative: Optional[BriefNarrative] = _call_structured_narrative(evidence_text)
    validation_error: Optional[str] = None
    if narrative is not None:
        validation_error = _validate_narrative(narrative, valid_numbers, raw_salary_values)

    if narrative is None or validation_error is not None:
        if narrative is not None and validation_error is not None:
            logger.warning("write_brief: LLM narrative failed validation (%s); retrying once", validation_error)
            narrative = _call_structured_narrative(evidence_text, retry_error=validation_error)
            if narrative is not None:
                validation_error = _validate_narrative(narrative, valid_numbers, raw_salary_values)

    if narrative is None or validation_error is not None:
        # The brief itself was never actually written by an LLM (the template
        # is pure Python) - say so plainly rather than reporting whatever
        # model happened to answer an earlier node's call this run, which
        # would misleadingly suggest the brief's own content came from it.
        if validation_error is not None:
            run_notes = run_notes.model_copy(
                update={
                    "assumptions": run_notes.assumptions + [
                        "LLM narrative failed validation; template brief used."
                    ],
                    "model_used": "template (no LLM)",
                }
            )
        elif narrative is None:
            run_notes = run_notes.model_copy(
                update={
                    "assumptions": run_notes.assumptions + [
                        "write_brief: structured LLM call unavailable/failed; used a deterministic "
                        "template brief instead."
                    ],
                    "model_used": "template (no LLM)",
                }
            )
        brief = _template_brief(request.role, request.location, stats, skills, signals, run_notes)
        # Also update the graph's own `assumptions` state (not just
        # `brief.run_notes.assumptions`) - cli.py/app.py's Details view reads
        # `state["assumptions"]` directly, not the brief's copy, so without
        # this the "Adzuna: N calls..." note (and the fallback notes just
        # added above) would only ever show up in the rendered brief.md, not
        # in the CLI/UI's own assumptions list.
        return {"brief": brief, "assumptions": run_notes.assumptions}

    # Whichever model actually answered this node's own narrative call,
    # None in mock mode - this IS the model that wrote the brief, unlike the
    # template-fallback branches above.
    run_notes = run_notes.model_copy(update={"model_used": get_last_model_used()})

    # Validation confirmed the LLM used the placeholder tokens (not a raw
    # number) wherever it mentioned pay - substitute the real figures in now,
    # after validation, so nothing downstream ever sees a literal
    # "{salary_median}" in the rendered brief. Deduped first (still at the
    # token stage, before substitution) in case the LLM mentioned the range
    # and the band in the same sentence despite rule 3 - see
    # `_dedupe_salary_band_phrase`'s own docstring.
    placeholder_values = _salary_placeholder_values(stats)
    summary = _substitute_salary_placeholders(_dedupe_salary_band_phrase(narrative.summary), placeholder_values)
    narrative_insights = [
        ni.model_copy(
            update={"text": _substitute_salary_placeholders(_dedupe_salary_band_phrase(ni.text), placeholder_values)}
        )
        for ni in narrative.insights
    ]
    # No filler: dedupe exact-text duplicates the LLM produced (never padded
    # back up - a thin market is allowed to end up with fewer insights).
    narrative_insights = _dedupe_by_text(narrative_insights)

    n_relevant = signals["n_relevant"]
    outlook_reason = narrative.outlook_reason
    if n_relevant < _LOW_DATA_THRESHOLD:
        # Code-enforced regardless of what the LLM wrote (same reasoning as
        # confidence/n_postings never trusting the LLM's own guess): this
        # caveat must always be present on a thin market, not just when the
        # model happens to remember to phrase it.
        outlook_reason = _low_data_caveat(n_relevant)
        summary = f"{summary.rstrip()} {_low_data_caveat(n_relevant)}"

    recommendations = Recommendations(
        job_title=narrative.recommended_title or request.role,
        salary_band=_salary_band(stats),
        top_skills=[s.name for s in skills[:5]],
    )
    brief = MarketBrief(
        role=request.role,
        location=request.location,
        summary=summary,
        insights=_assemble_insights(narrative_insights, stats, skills),
        recommendations=recommendations,
        outlook=Outlook(level=narrative.outlook_level, reason=outlook_reason),
        run_notes=run_notes,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
    # See the template-fallback branch above for why `assumptions` is
    # returned here too, not just folded into `brief.run_notes`.
    return {"brief": brief, "assumptions": run_notes.assumptions}
