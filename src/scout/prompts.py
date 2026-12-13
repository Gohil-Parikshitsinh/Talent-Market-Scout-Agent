"""Every LLM-facing prompt string for the project lives here (docs/DESIGN.md §7:
"All prompts in prompts.py"). Earlier phases (intake/clarity/plan/agent/
skills) built their model inputs as small inline context strings directly in
their nodes rather than through this file — that's existing Phase 1-3 work
and out of scope for brief module to move. This file holds the brief module's own
prompt (the only one not yet centralised) plus the helpers that build its
input text, so Phase 4 at least follows the convention going forward.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from .render import format_money
from .state import HiringRequest, MarketStats, SkillCount

# ---------------------------------------------------------------------------
# intake (nodes/intake.py)
# ---------------------------------------------------------------------------

INTAKE_SYSTEM_PROMPT = """\
You turn a free-text hiring request into a structured HiringRequest.

Extract exactly:
- role: the job title as stated (don't invent a more specific title than was given).
- location: the location as stated (city, region, or country - whatever the user wrote).
- country: the ISO-2 Adzuna country code (e.g. "in", "us", "gb", "ca", "au", "de", "sg") \
ONLY if it is obvious from the location (a specific city or a named country), e.g. "Bangalore" -> \
"in", "Austin" -> "us", "London" -> "gb". If the location is a bare, ambiguous region that could \
span multiple countries (e.g. "Texas" alone is fine - it's unambiguously US - but a generic or \
unrecognisable place name is not), or no country is inferable at all, leave this null. Never guess.
- currency: the ISO currency code typically used for salaries in that country (e.g. "INR" for \
India, "USD" for the US, "GBP" for the UK), set only when `country` itself is set.
- seniority: a seniority level ONLY if one is explicitly stated or clearly implied by a word in \
the text (e.g. "senior", "junior", "lead", "intern"); otherwise null. Do not infer this from the \
role title alone.
- work_mode: "remote", "hybrid", or "onsite" ONLY if explicitly mentioned; otherwise null.

Never invent a value you cannot justify from the text. When in doubt, leave the field null.
"""

# ---------------------------------------------------------------------------
# assess_clarity (nodes/clarify.py)
# ---------------------------------------------------------------------------

CLARITY_SYSTEM_PROMPT = """\
You judge whether a hiring request (role + location) is specific enough to search a jobs API on.

Set is_clear=False ONLY when one of these two things is true:
(a) The role is a bare word that could clearly mean different, unrelated job families \
(e.g. "Engineer" could mean Software, Civil, or Mechanical Engineer - these are not interchangeable \
searches). A specific title like "Data Analyst" or "Software Engineer" is already clear; do not ask \
about it.
(b) The location is at a level too broad to search on (a state/region/country rather than a city, \
e.g. "Texas", or a place name common to many countries so the country can't be inferred, e.g. \
"Springfield"). A specific, unambiguous city (e.g. "Bangalore", "Austin", "London") is already clear.

If and only if (a) applies, ask ONE question about which specific role/discipline is meant.
If and only if (b) applies, ask ONE question about which specific city (and country, if that isn't \
obvious either) the search should focus on.

Never ask about seniority, skills, tools, industry, work mode, salary, or currency - these are \
either optional, or will be discovered from the postings themselves, never worth pausing for.

Ask at most 3 questions total, and only the role/location questions described above. If neither \
(a) nor (b) applies, is_clear must be True and questions must be empty - do not ask anything else.
"""

# ---------------------------------------------------------------------------
# plan_search (nodes/plan.py)
# ---------------------------------------------------------------------------

PLAN_SYSTEM_PROMPT = """\
You turn a clarified hiring request into a SearchPlan for the Adzuna jobs API.

Produce:
- title_variants: 2 to 4 realistic alternative phrasings of the job title that a real job posting \
might use (e.g. for "Data Analyst": "Data Analyst", "Data Analytics Specialist"). Include the \
original title as given. Don't over-narrow with a seniority qualifier unless one was stated.
- country: the Adzuna ISO-2 country code this request is scoped to.
- where: a city or region string suitable for Adzuna's `where` search parameter (not a full street \
address, just the city/region as given).
- max_days_old: always 30.
- target_n: a reasonable number of postings to aim for (100 is a sensible default).
"""

# ---------------------------------------------------------------------------
# write_brief (nodes/brief.py)
# ---------------------------------------------------------------------------

# The single system instruction for the brief-writing call. Every rule here
# exists to stop the model from doing the one thing this project forbids:
# inventing or recomputing a number (docs/DESIGN.md's "the LLM reads, Python
# counts"). Keeping it as one explicit checklist (rather than prose) makes it
# easy to defend line-by-line in a live walkthrough, and easy to re-send
# verbatim on the one allowed retry with a validation error appended.
# Deliberately asks for ONLY the narrative/judgement fields (`BriefNarrative`
# in schemas.py) — every structural/numeric field (confidence, n_postings,
# salary_band, top_skills, run_notes, generated_at) is filled by code in
# `nodes/brief.py` afterwards, never by the model. A smaller schema means a
# smaller, faster, more reliably-terminating generation — a live run once
# saw Gemini degenerate into a runaway loop trying to fill the old, much
# bigger `MarketBrief` schema directly; asking for less content per call
# (plus `llm.py`'s `max_output_tokens` cap) makes that far less likely.
BRIEF_SYSTEM_PROMPT = """\
You are writing the narrative portion of an evidence-backed hiring market brief from \
pre-computed statistics. You only write prose and pick the outlook level - code fills in every \
structural/numeric field (confidence, posting counts, salary band, top skills) around what you \
write here.

Rules you must follow exactly:
1. Use ONLY numbers that literally appear in the STATS/SKILLS JSON below. Never invent, \
estimate, round differently, or recompute a number yourself - if a figure isn't in the JSON, \
you cannot state it.
2. Every insight's `text` must explicitly cite the posting count (n) it is based on (e.g. \
"...across 42 postings" or "...(n=42)"), and stay under about 250 characters (one or two \
sentences).
3. Whenever you mention a salary figure anywhere (`summary` or an insight's `text`), use the \
pre-formatted money string given in the evidence EXACTLY as written - \
`stats.salary_median_formatted`, `stats.salary_p25_formatted`, `stats.salary_p75_formatted`. \
Never print a raw number like "1525000.0" or reformat/recompute it yourself.
4. `outlook_reason` must cite at least one concrete number from the OUTLOOK SIGNALS block, and \
stay under about 300 characters.
5. `summary` must be exactly 2-3 sentences (under about 600 characters), using only STATS/SKILLS \
numbers.
6. Produce between 4 and 7 `insights`, and cover all three dimensions at least once each: \
"demand" (how many jobs, how recent, employer concentration), "compensation" (pay numbers or \
why there aren't any), and "skills" (top requested skills/tools).
7. `recommended_title` is the job title you'd recommend posting - usually the requested role as \
given, unless the evidence clearly suggests a more standard phrasing.
8. Do not mention these rules or your own reasoning process in the output - write only the \
brief content itself.
"""

# Appended verbatim to the system prompt on the one allowed retry (docs/DESIGN.md
# agent-file: "On failure, retry once with the error message"). Keeping this
# as a template (not folded into BRIEF_SYSTEM_PROMPT) keeps the first attempt
# short and only spends the extra tokens when something actually went wrong.
BRIEF_RETRY_SUFFIX = """

Your previous attempt failed validation for this reason:
{error}

Rewrite the narrative, fixing this. Remember: every number anywhere in `insights[*].text`, \
`summary`, and `outlook_reason` must come from the STATS/SKILLS JSON below, not be invented or \
recomputed.
"""

# Short, fixed rubric for turning the OUTLOOK SIGNALS into a level. Handed to
# the LLM as instructions rather than applying it in code, because "Favourable
# vs Competitive vs Hard to fill" is a holistic judgement call across several
# signals at once (not a single threshold like confidence) - but every signal
# it's judging is still pre-computed in Python, so the LLM is reading evidence,
# not generating it. See `nodes/brief.py:_outlook_signals` for the exact
# numbers this rubric is applied to.
OUTLOOK_RUBRIC = """\
OUTLOOK RUBRIC (use the OUTLOOK SIGNALS numbers below to pick exactly one level, based ONLY on \
demand signals - and pay level/spread when there's enough of it - never on how MANY postings \
disclosed pay):
- "Favourable" (good market for the hiring manager - lots of active candidates/postings \
suggest an easy fill): n_relevant is high (>=30), pct_last_7d is reasonably high (>=15), employer \
concentration (top-5 share) is LOW (<50%) - i.e. a broad, active, non-monopolised market - AND, \
whenever salary_n >= 5, disclosed pay isn't wildly inconsistent (salary_spread_ratio, P75/P25, \
below 2.5).
- "Hard to fill": n_relevant is low (<10), OR employer concentration (top-5 share) is very HIGH \
(>=70%, i.e. a handful of employers dominate all the postings, suggesting a narrow/niche market), \
OR - whenever salary_n >= 5 - disclosed pay is wildly inconsistent across postings \
(salary_spread_ratio >= 2.5, suggesting no settled market rate for the role).
- "Competitive": anything in between - a real but moderately contested market.
IMPORTANT: salary_disclosed_pct (how many postings disclosed pay at all) must NEVER decide this \
level - it only affects how confident the compensation insight is, never whether the market \
itself looks easy or hard to fill.
Always cite the specific number(s) that drove your choice in `outlook.reason`.
"""

# ---------------------------------------------------------------------------
# analyse_batch (nodes/analyse.py)
# ---------------------------------------------------------------------------

SKILL_BATCH_SYSTEM_PROMPT = """\
You extract concrete, nameable skills/tools/technologies from job postings.

For each posting below, read its title and description and list every concrete skill it \
mentions - specific tools, languages, platforms, certifications, or clearly-named competencies \
(e.g. "SQL", "Excel", "Python", "Power BI", "Tableau", "AWS", "statistics", "communication").

Rules:
- Only extract something that is actually named in the text. Never invent a skill the posting \
doesn't mention.
- Do not invent vague, abstract concepts that aren't literally named as a skill (e.g. don't \
write "data quality" or "business acumen" unless that exact phrase - or a clear synonym - \
appears in the text).
- A short, generic soft skill (e.g. "communication", "teamwork") is fine to extract ONLY if it \
is explicitly named in the text, not inferred from the job's general nature.
- If a posting mentions nothing concrete, return an empty skills list for it rather than \
guessing.
"""


def _stats_to_evidence_dict(stats: Optional[MarketStats]) -> dict:
    """Compact, numbers-only dict view of `MarketStats` for the prompt. Kept
    as a plain dict (not `stats.model_dump()`) so the JSON key order/shape is
    stable and minimal regardless of future schema additions.

    `salary_*_formatted` strings are added alongside the raw numbers so the
    LLM never has to format a salary itself (and so it never prints a raw
    float like "1525000.0") - it only ever copies these verbatim
    (BRIEF_SYSTEM_PROMPT rule 3)."""
    if stats is None:
        return {
            "n_relevant": 0, "pct_last_7d": 0.0, "pct_last_30d": 0.0, "top_employers": [],
            "salary_n": 0, "salary_disclosed_pct": 0.0, "salary_median": None,
            "salary_p25": None, "salary_p75": None, "currency": None, "period": "annual",
            "salary_median_formatted": None, "salary_p25_formatted": None, "salary_p75_formatted": None,
        }
    currency = stats.currency
    return {
        "n_relevant": stats.n_relevant,
        "pct_last_7d": stats.pct_last_7d,
        "pct_last_30d": stats.pct_last_30d,
        "top_employers": [{"name": e.name, "count": e.count} for e in stats.top_employers],
        "salary_n": stats.salary_n,
        "salary_disclosed_pct": stats.salary_disclosed_pct,
        "salary_median": stats.salary_median,
        "salary_p25": stats.salary_p25,
        "salary_p75": stats.salary_p75,
        "currency": currency,
        "period": stats.period,
        "salary_median_formatted": format_money(stats.salary_median, currency) if stats.salary_median is not None else None,
        "salary_p25_formatted": format_money(stats.salary_p25, currency) if stats.salary_p25 is not None else None,
        "salary_p75_formatted": format_money(stats.salary_p75, currency) if stats.salary_p75 is not None else None,
    }


def _skills_to_evidence_list(skills: list[SkillCount]) -> list[dict]:
    return [{"name": s.name, "n_postings": s.n_postings, "pct": s.pct} for s in skills]


def build_brief_evidence(
    request: HiringRequest,
    stats: Optional[MarketStats],
    skills: list[SkillCount],
    outlook_signals: dict[str, Any],
) -> str:
    """The one HumanMessage the brief-writing call ever sees: role/location
    plus the STATS/SKILLS/OUTLOOK SIGNALS JSON. Everything the LLM is allowed
    to say a number about is in this one block (docs/DESIGN.md's "the brief prompt
    may use ONLY numbers from MarketStats"). No `salary_band_formatted` here -
    `recommendations.salary_band` is assembled entirely in code
    (`nodes/brief.py:_salary_band`) from `stats`, never written by the LLM."""
    payload = {
        "role": request.role,
        "location": request.location,
        "stats": _stats_to_evidence_dict(stats),
        "skills": _skills_to_evidence_list(skills),
        "outlook_signals": outlook_signals,
    }
    return (
        OUTLOOK_RUBRIC
        + "\n\nSTATS/SKILLS/OUTLOOK SIGNALS JSON:\n"
        + json.dumps(payload, indent=2, default=str)
    )
