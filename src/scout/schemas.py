"""Output schemas for the final `MarketBrief` (Phase 4/brief module).

docs/DESIGN.md's golden rule applies here more than anywhere else: "the LLM reads,
Python counts". Every numeric field an `Insight` could reference (confidence,
n_postings) is **computed in code** (`confidence_for`) and the LLM's own
opinion on them is overwritten after generation in `nodes/brief.py` — the
model is only trusted to turn already-computed numbers into readable prose,
never to invent or grade its own evidence.

Field `description`s matter a lot here: in live mode Gemini's structured
output is guided by them (langchain passes them through as the JSON-schema
"description" for each field), so they're written as explicit instructions
("must cite...", "only from STATS/SKILLS JSON"), not just human-readable notes.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from . import config
from .state import QA


def confidence_for(n: int) -> Literal["High", "Medium", "Low"]:
    """The *only* place an Insight's confidence is decided. Thresholds come
    from `config.py` (docs/DESIGN.md §3: "computed in code, LLM can't override") so
    a live Gemini call's own guess at confidence is never trusted —
    `nodes/brief.py` overwrites whatever the LLM wrote with this.
    """
    if n >= config.CONFIDENCE_HIGH_MIN:
        return "High"
    if n >= config.CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


class Insight(BaseModel):
    """One bullet of the brief's evidence table. `confidence`/`n_postings` are
    always overwritten by `nodes/brief.py` after generation (see
    `confidence_for`) — the LLM's own values here are a placeholder the code
    never actually trusts, but must still satisfy the schema while the model
    composes `text`.
    """

    dimension: Literal["demand", "compensation", "skills"] = Field(
        ..., description="Which of the three required areas this insight is about."
    )
    text: str = Field(
        ...,
        description=(
            "One or two sentences of plain-English narration. Must use ONLY numbers that appear "
            "in the STATS/SKILLS evidence JSON you were given (never invent or compute a new "
            "number), and must explicitly cite the posting count (n) this insight is based on."
        ),
    )
    confidence: Literal["High", "Medium", "Low"] = Field(
        ...,
        description=(
            "Your best guess at evidence strength for this insight (High/Medium/Low); the "
            "calling code recomputes and overwrites this from the exact posting count, so it is "
            "not load-bearing, but must still be one of these three values."
        ),
    )
    n_postings: int = Field(
        ...,
        description=(
            "The number of postings this insight's evidence is drawn from, taken directly from "
            "the STATS/SKILLS JSON (e.g. n_relevant for a demand insight, a skill's n_postings for "
            "a skills insight). The calling code overwrites this too, but it must be a real number "
            "from the evidence, not invented."
        ),
    )


class NarrativeInsight(BaseModel):
    """The LLM's half of one `Insight` — just `dimension` + `text`.
    `confidence`/`n_postings` aren't asked for at all here (unlike the old,
    bigger `Insight` schema the LLM used to fill directly): `nodes/brief.py`
    computes and attaches them in code after generation, so there's nothing
    for the model to get wrong or need overwritten.
    """

    dimension: Literal["demand", "compensation", "skills"] = Field(
        ..., description="Which of the three required areas this insight is about."
    )
    text: str = Field(
        ...,
        max_length=260,
        description=(
            "One or two sentences (under ~250 characters) of plain-English narration. Must use "
            "ONLY numbers that appear in the STATS/SKILLS evidence JSON you were given (never "
            "invent or compute a new number), and must explicitly cite the posting count (n) this "
            "insight is based on. NEVER write a salary/pay figure directly - use the literal "
            "{salary_median}/{salary_p25}/{salary_p75}/{salary_band} placeholder token instead; it "
            "is substituted with the real formatted figure after you respond."
        ),
    )


class BriefNarrative(BaseModel):
    """The ONLY thing a live Gemini call is ever asked to generate for the
    brief (`nodes/brief.py:write_brief`) — deliberately much smaller than the
    full `MarketBrief`: no confidence, no posting counts, no salary band, no
    top-skills list, no run notes, no timestamp. Every one of those is
    assembled in code from `MarketStats`/`SkillCount` straight after this
    call returns. Asking for less content per call means a smaller, faster,
    more reliably-terminating generation - the old, much bigger schema once
    led a live Gemini call to degenerate into a runaway loop trying to fill
    it out in full.
    """

    summary: str = Field(
        ...,
        max_length=620,
        description=(
            "2-3 sentence executive summary (under ~600 characters), using only STATS/SKILLS "
            "numbers. NEVER write a salary/pay figure directly - use the literal "
            "{salary_median}/{salary_p25}/{salary_p75}/{salary_band} placeholder token instead."
        ),
    )
    insights: list[NarrativeInsight] = Field(
        ...,
        min_length=1,
        max_length=7,
        description=(
            "Up to 7 insights (aim for 4-7 when there's enough distinct evidence, but NEVER pad "
            "or repeat the same point just to reach 4 - a thin market producing fewer, all-distinct "
            "insights is correct, not an error). Cover demand, compensation, and skills each at "
            "least once ONLY if you have genuine distinct evidence for each; never invent a second "
            "insight that just restates an earlier one in different words."
        ),
    )
    outlook_level: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        ..., description="Overall hiring outlook for this role/location, per the rubric you were given."
    )
    outlook_reason: str = Field(
        ...,
        max_length=320,
        description=(
            "One sentence (under ~300 characters) justifying `outlook_level` that cites at least "
            "one concrete number from the OUTLOOK SIGNALS you were given — never a bare adjective "
            "with no number attached."
        ),
    )
    recommended_title: str = Field(
        ..., description="Recommended job title to post, usually the requested role as given."
    )


class Recommendations(BaseModel):
    """Actionable summary a hiring manager can skim in five seconds."""

    job_title: str = Field(..., description="Recommended job title to post, usually the requested role as given.")
    salary_band: str = Field(
        ...,
        description=(
            "'P25-P75 {currency}' using the exact STATS figures if stats.salary_median is not "
            "None, else the literal string 'insufficient data to report a salary band'. Never "
            "invent a number here."
        ),
    )
    top_skills: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Up to 5 skill names, taken verbatim from the SKILLS evidence, most in-demand first.",
    )


class Outlook(BaseModel):
    """Hiring-difficulty verdict. See `nodes/brief.py`'s `_outlook_signals` and
    its docstring for the exact rubric handed to the LLM."""

    level: Literal["Favourable", "Competitive", "Hard to fill"] = Field(
        ..., description="Overall hiring outlook for this role/location, per the rubric you were given."
    )
    reason: str = Field(
        ...,
        description=(
            "One sentence justifying `level` that cites at least one concrete number from the "
            "OUTLOOK SIGNALS you were given (e.g. a percentage or count) — never a bare adjective "
            "with no number attached."
        ),
    )


class RunNotes(BaseModel):
    """Audit trail of the run. Filled entirely in code from `AgentState` by
    `nodes/brief.py` (never by the LLM) — these are facts about *how the run
    went*, not something a language model should be narrating or inventing.
    """

    questions_asked: list[QA] = Field(
        default_factory=list, description="Every clarifying question asked and the answer given, in order."
    )
    postings_analysed: int = Field(..., description="Total postings collected and analysed for this run.")
    fetch_attempts: int = Field(..., description="How many broaden+refetch cycles ran (capped at MAX_FETCH_RETRIES).")
    assumptions: list[str] = Field(default_factory=list, description="Every default/broaden decision made during the run.")
    errors: list[str] = Field(default_factory=list, description="Every external-call failure logged during the run.")
    model_used: Optional[str] = Field(
        None,
        description=(
            "Which configured Gemini model (from LLM_MODELS) actually answered the brief-writing "
            "call, via the fallback chain in llm.py — visible here so a human can tell whether a "
            "fallback model had to step in. Literally \"template (no LLM)\" when write_brief fell "
            "back to the deterministic template (no model ever produced the brief's content). None "
            "in mock mode, or if no live call ever succeeded."
        ),
    )


class MarketBrief(BaseModel):
    """The final structured output of the whole pipeline (docs/DESIGN.md §2: "Brief
    produced through Pydantic structured output — never parsed from free
    text"). `run_notes` is always code-filled; `insights[*].confidence` /
    `n_postings` are always code-overwritten; everything else is the LLM's
    prose, constrained to only the numbers it was shown.
    """

    role: str = Field(..., description="The role this brief is about, as understood/clarified.")
    location: str = Field(..., description="The location this brief is about, as understood/clarified.")
    summary: str = Field(
        ..., description="2-3 sentence executive summary of the market, using only STATS/SKILLS numbers."
    )
    insights: list[Insight] = Field(
        ...,
        min_length=1,
        max_length=7,
        description=(
            "Up to 7 insights, deduped by text - never padded with repeated/filler content. A "
            "thin market (few relevant postings) may legitimately have fewer than 4."
        ),
    )
    recommendations: Recommendations = Field(..., description="Actionable job-title/salary-band/top-skills summary.")
    outlook: Outlook = Field(..., description="Favourable/Competitive/Hard to fill verdict with a cited reason.")
    run_notes: RunNotes = Field(..., description="Audit trail; always filled from AgentState in code, not by you.")
    generated_at: str = Field(..., description="ISO 8601 UTC timestamp this brief was generated, filled in code.")
