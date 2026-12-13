"""AgentState and the Pydantic v2 models that flow through it.

Frozen after Phase 1 (docs/DESIGN.md §5 rule 6): every node/router in every later
phase reads/writes exactly these keys, so a schema change here ripples
everywhere and needs main-agent sign-off.

Two fields below (`stats`, `brief`) and the batch item type for `batch_results`
reference Pydantic models (`MarketStats`, `SkillBatch`, `SkillCount`,
`MarketBrief`) that don't exist yet — they belong to analysis module
(Phase 3) and brief module (Phase 4). Rather than guess their shape now, those
fields are typed loosely (`Any`) with a comment pointing at who owns the real
type; the owning module tightens the annotation when they add their model,
which is an explicitly-anticipated, main-agent-approved schema change, not a
violation of the freeze.

Phase 3 (analysis) update: `MarketStats`, `PostingSkills`,
`SkillBatch`, `SkillCount` added below and `stats`/`batch_results`/`skills`
tightened accordingly.

Phase 4 (brief) update: `brief` tightened from `Any` to
`Optional[MarketBrief]`. `MarketBrief` (and its nested `Insight`/
`Recommendations`/`Outlook`/`RunNotes`) live in `schemas.py`, not here, since
they're the brief module's own output schema, not an intermediate state model —
imported at the bottom of this file to avoid a circular import (`schemas.py`
imports `QA` from this module).
"""

import operator
from typing import TYPE_CHECKING, Annotated, Literal, Optional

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
        False, description="Source-estimated (not employer-disclosed) pay; counts as NOT disclosed per docs/DESIGN.md §3."
    )
    created: str = Field(..., description="ISO 8601 posting date; drives the recency/outlook signal.")
    description: str = Field(..., description="Truncated description text; the only thing the skills LLM reads.")
    contract_time: Optional[str] = Field(None, description="full_time/part_time if provided; informs outlook/filters.")
    url: str = Field(..., description="Link back to the real posting, so every number traces to evidence.")


class EmployerCount(BaseModel):
    """One row of `MarketStats.top_employers`: a company and how many of the
    (deduped) relevant postings it posted."""

    name: str = Field(..., description="Employer display name.")
    count: int = Field(..., description="Number of relevant postings from this employer.")


class MarketStats(BaseModel):
    """Pure-Python market numbers computed in `nodes/stats.py`. docs/DESIGN.md's
    golden rule for this module: the LLM never computes or overrides any of
    these — `write_brief` (Phase 4/brief module) may only narrate them.

    Salary fields (`salary_median`, `salary_p25`, `salary_p75`, `currency`)
    are `None` whenever `salary_n < SALARY_MIN_DISCLOSURES` — too few
    employer-disclosed figures to report a trustworthy distribution.
    `salary_n`/`salary_disclosed_pct` are still reported in that case (they
    *are* the evidence for why pay couldn't be summarised).
    """

    n_relevant: int = Field(..., description="Deduped relevant posting count the rest of these stats are based on.")
    pct_last_7d: float = Field(..., description="% of n_relevant posted in the last 7 days.")
    pct_last_30d: float = Field(..., description="% of n_relevant posted in the last 30 days.")
    top_employers: list[EmployerCount] = Field(
        default_factory=list, max_length=5, description="Top 5 employers by posting count."
    )
    salary_n: int = Field(..., description="Count of postings with employer-disclosed (non-predicted) pay.")
    salary_disclosed_pct: float = Field(..., description="salary_n / n_relevant, as a percentage.")
    salary_median: Optional[float] = Field(None, description="Median annualised disclosed salary, or None if salary_n too low.")
    salary_p25: Optional[float] = Field(None, description="25th percentile annualised disclosed salary, or None.")
    salary_p75: Optional[float] = Field(None, description="75th percentile annualised disclosed salary, or None.")
    currency: Optional[str] = Field(None, description="Currency the salary figures are reported in, or None if withheld.")
    period: Literal["annual"] = Field("annual", description="Salary figures are always normalised to an annual period.")


class PostingSkills(BaseModel):
    """One posting's raw extracted skills, as the LLM saw them (pre-alias-merge)."""

    posting_id: str = Field(..., description="Posting id these skills were extracted from.")
    skills: list[str] = Field(default_factory=list, description="Raw skill/tool/technology strings mentioned.")


class SkillBatch(BaseModel):
    """Structured output of one `analyse_batch` call (one `BATCH_SIZE` chunk
    of postings). `note` is set instead of raising when the LLM call itself
    failed, so a bad batch degrades to "no skills from this batch" rather
    than crashing the run (docs/DESIGN.md §7)."""

    items: list[PostingSkills] = Field(default_factory=list, description="One entry per posting in the batch (best-effort).")
    note: Optional[str] = Field(None, description="Set when this batch's LLM call failed or was skipped; never raised.")


class SkillCount(BaseModel):
    """One row of the merged top-15 skill list: a canonical skill name and
    how many distinct postings mention it (counted once per posting even if
    repeated in one description)."""

    name: str = Field(..., description="Canonical (alias-merged) skill display name.")
    n_postings: int = Field(..., description="Number of distinct postings mentioning this skill.")
    pct: float = Field(..., description="n_postings / n_relevant, as a percentage.")


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """Everything that flows through the graph. See docs/DESIGN.md §3 for the table this mirrors."""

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

    api_errors: list[str]  # every external-call failure, logged not raised (docs/DESIGN.md §7)

    stats: Optional[MarketStats]  # computed in pure Python by nodes/stats.py, no LLM involved

    # Send() fan-in from analyse_batch; operator.add concatenates each batch's
    # result list rather than overwriting, since batches run in parallel.
    batch_results: Annotated[list[SkillBatch], operator.add]

    skills: list[SkillCount]  # merged/alias-normalised top-15 across all batch_results

    assumptions: list[str]  # every default applied / broaden decision made, surfaced in the brief for honesty

    brief: Optional["MarketBrief"]  # final structured output (schemas.py); string forward-ref, see import at bottom


if TYPE_CHECKING:
    # Only for static type checkers; the real (runtime) binding that lets
    # `get_type_hints`/langgraph resolve the "MarketBrief" forward reference
    # above is the plain import at the very bottom of this file.
    from .schemas import MarketBrief

# Runtime import of MarketBrief, deliberately placed here (end of file, after
# every model `schemas.py` itself imports from this module — HiringRequest,
# QA, etc. — is already defined). `schemas.py` does `from .state import QA` at
# its top; since this module is already present (partially initialised) in
# `sys.modules` by the time we reach this line, that import succeeds instead
# of deadlocking, and this binds the module-global name `MarketBrief` that the
# AgentState TypedDict's string annotation above needs once something (e.g.
# `StateGraph(AgentState)` in graph.py) calls `get_type_hints` on it.
from .schemas import MarketBrief  # noqa: E402  (intentional: see docstring/comment above)
