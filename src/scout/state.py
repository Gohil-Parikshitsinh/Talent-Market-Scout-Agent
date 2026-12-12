"""AgentState and the Pydantic v2 models that flow through it.

Frozen after Phase 1 (CLAUDE.md §5 rule 6): every node/router in every later
phase reads/writes exactly these keys, so a schema change here ripples
everywhere and needs main-agent sign-off.

Two fields below (`stats`, `brief`) and the batch item type for `batch_results`
reference Pydantic models (`MarketStats`, `SkillBatch`, `SkillCount`,
`MarketBrief`) that don't exist yet — they belong to analysis-engineer
(Phase 3) and brief-writer (Phase 4). Rather than guess their shape now, those
fields are typed loosely (`Any`) with a comment pointing at who owns the real
type; the owning subagent tightens the annotation when they add their model,
which is an explicitly-anticipated, main-agent-approved schema change, not a
violation of the freeze.
"""

import operator
from typing import Annotated, Any, Optional

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

# ---------------------------------------------------------------------------
# Pydantic v2 input / intermediate models
# ---------------------------------------------------------------------------


class HiringRequest(BaseModel):
    """Structured parse of the user's free-text hiring request."""

    role: str = Field(..., description="Job title as stated or clarified, e.g. 'Data Analyst'.")
    location: str = Field(..., description="Location as stated or clarified, e.g. 'Bangalore'.")
    country: Optional[str] = Field(
        None, description="ISO-2 country code (e.g. 'in', 'us'); Adzuna partitions by country, so we need one before searching."
    )
    seniority: Optional[str] = Field(
        None, description="Seniority level if stated/inferable (e.g. 'senior'); narrows title variants in plan_search."
    )
    work_mode: Optional[str] = Field(
        None, description="remote/hybrid/onsite if mentioned; informative for the brief, not required to search."
    )
    currency: Optional[str] = Field(
        None, description="Currency code to report salaries in (e.g. 'INR'); usually inferred from country."
    )


class ClarityCheck(BaseModel):
    """LLM judgement of whether `HiringRequest` is specific enough to search on."""

    is_clear: bool = Field(..., description="False => route to clarify() instead of plan_search.")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 targeted questions to resolve ambiguity; empty when is_clear.",
    )
    reason: str = Field(..., description="Why it is/isn't clear; surfaced in assumptions/brief notes if we proceed anyway.")


class QA(BaseModel):
    """One clarifying question + the user's answer, kept for the run's audit trail."""

    question: str = Field(..., description="The question asked during clarify().")
    answer: str = Field(..., description="The user's raw answer (or a logged default if none was given).")


class SearchPlan(BaseModel):
    """What plan_search decided to actually query Adzuna with."""

    title_variants: list[str] = Field(..., description="2-4 title phrasings to search, to catch wording differences.")
    country: str = Field(..., description="ISO-2 country code to scope the Adzuna search to.")
    where: str = Field(..., description="Location string passed to Adzuna's `where` param.")
    max_days_old: int = Field(..., description="Recency cutoff in days; widened by broaden_plan on a thin market.")
    target_n: int = Field(..., description="Postings we'd like to collect; not a hard cap, just a stopping guide.")


class Posting(BaseModel):
    """One normalised job posting, the atomic unit everything downstream counts."""

    id: str = Field(..., description="Adzuna posting id; primary dedupe key.")
    title: str = Field(..., description="Posting title as returned by the source.")
    company: str = Field(..., description="Employer display name; used for 'top employers'.")
    location: str = Field(..., description="Posting location display string.")
    salary_min: Optional[float] = Field(None, description="Raw min salary from the source, pre-normalisation.")
    salary_max: Optional[float] = Field(None, description="Raw max salary from the source, pre-normalisation.")
    salary_is_predicted: bool = Field(
        False, description="Source-estimated (not employer-disclosed) pay; counts as NOT disclosed per CLAUDE.md §3."
    )
    created: str = Field(..., description="ISO 8601 posting date; drives the recency/outlook signal.")
    description: str = Field(..., description="Truncated description text; the only thing the skills LLM reads.")
    contract_time: Optional[str] = Field(None, description="full_time/part_time if provided; informs outlook/filters.")
    url: str = Field(..., description="Link back to the real posting, so every number traces to evidence.")


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """Everything that flows through the graph. See CLAUDE.md §3 for the table this mirrors."""

    raw_input: str  # original user text, kept verbatim so re-parses can refer back to it

    request: HiringRequest  # current best structured understanding of what's being hired for

    clarity: Optional[ClarityCheck]  # last assess_clarity verdict; None before the first check

    qa_log: list[QA]  # every clarifying question asked + answer given, for the run notes/audit trail

    clarify_rounds: int  # how many times we've interrupted for clarification; capped at MAX_CLARIFY_ROUNDS

    plan: Optional[SearchPlan]  # current search plan; replaced by broaden_plan if the market is thin

    # agent<->tools message loop (Phase 2); `add_messages` appends rather than
    # overwrites so the ToolNode conversation accumulates turn by turn.
    messages: Annotated[list, add_messages]

    postings: list[Posting]  # deduped, normalised, relevant postings collected so far

    fetch_attempts: int  # how many times we've broadened+refetched; capped at MAX_FETCH_RETRIES

    api_errors: list[str]  # every external-call failure, logged not raised (CLAUDE.md §7)

    stats: Optional[Any]  # MarketStats (analysis-engineer, Phase 3) once computed in pure Python

    # Send() fan-in from analyse_batch; operator.add concatenates each batch's
    # result list rather than overwriting, since batches run in parallel.
    batch_results: Annotated[list[Any], operator.add]  # list[SkillBatch] (analysis-engineer, Phase 3)

    skills: list[Any]  # list[SkillCount] (analysis-engineer, Phase 3), merged/normalised across batches

    assumptions: list[str]  # every default applied / broaden decision made, surfaced in the brief for honesty

    brief: Optional[Any]  # MarketBrief (brief-writer, Phase 4), the final structured output
