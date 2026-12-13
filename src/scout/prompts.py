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
#
# Salary placeholders (rule 3): a *separate* live run saw Gemini degenerate
# into an endless whitespace loop specifically while trying to reproduce a
# formatted money string like "₹15.25 LPA" - so the model is never asked to
# write a salary figure at all any more, formatted or raw. It writes the
# literal token `{salary_median}`/`{salary_p25}`/`{salary_p75}`/
# `{salary_band}` instead, and `nodes/brief.py:_substitute_salary_placeholders`
# replaces it with the real `format_money(...)` value (or "not enough
# disclosed salaries") after generation and validation. The evidence JSON
# below correspondingly carries only raw numbers for salary - never a
# pre-formatted string, and never the ₹ symbol - so there is nothing for the
# model to even try copying.
BRIEF_SYSTEM_PROMPT = """\
You are writing the narrative portion of an evidence-backed hiring market brief from \
pre-computed statistics. You only write prose and pick the outlook level - code fills in every \
structural/numeric field (confidence, posting counts, salary figures, salary band, top skills) \
around what you write here.

Rules you must follow exactly:
1. Use ONLY numbers that literally appear in the STATS/SKILLS JSON below. Never invent, \
estimate, round differently, or recompute a number yourself - if a figure isn't in the JSON, \
you cannot state it.
2. Every insight's `text` must explicitly cite the posting count (n) it is based on (e.g. \
"...across 42 postings" or "...(n=42)"), and stay under about 250 characters (one or two \
sentences).
3. NEVER write a salary/pay figure yourself - no number, no currency symbol, nothing. Whenever \
you would mention the median pay, P25, P75, or a salary band anywhere in `summary` or an \
insight's `text`, write the LITERAL placeholder token instead, exactly as spelled, curly braces \
and all: `{salary_median}`, `{salary_p25}`, `{salary_p75}`, or `{salary_band}`. Nothing else goes \
in its place - not the number from the JSON, not your own guess at formatting it. These tokens \
are replaced with the real figures (or "not enough disclosed salaries" if there isn't enough \
data) after you respond. Writing an actual salary number anywhere is a validation failure. In any \
one sentence, use EITHER the `{salary_p25}`/`{salary_p75}` range OR `{salary_band}` - never both \
together, since they say the same thing twice (a bare number range, then the same range again as \
a pre-joined band string).
4. `outlook_reason` must cite at least one concrete number from the OUTLOOK SIGNALS block, and \
stay under about 300 characters.
5. `summary` must be exactly 2-3 sentences (under about 600 characters), using only STATS/SKILLS \
numbers and the salary placeholder tokens above wherever pay is mentioned.
6. Produce up to 7 `insights`, covering "demand" (how many jobs, how recent, employer \
concentration), "compensation" (pay - using the placeholder tokens, never a number, or why there \
isn't enough data), and "skills" (top requested skills/tools) each once IF you have genuine, \
distinct evidence for it. NEVER pad or repeat - if there isn't enough distinct evidence for 4 \
insights, write fewer; two insights that just restate the same fact in different words is a \
validation failure, not a way to reach a minimum count.
7. If n_relevant is below 10, say so plainly: `outlook_reason` must be exactly "Directional \
only: just {n} posting(s) found, too few to judge reliably." (with the real count), and `summary` \
must also mention this - the market is too thin to read with normal confidence, however the \
numbers otherwise look.
8. `recommended_title` is the job title you'd recommend posting - usually the requested role as \
given, unless the evidence clearly suggests a more standard phrasing.
9. Do not mention these rules or your own reasoning process in the output - write only the \
brief content itself.
"""

# Appended verbatim to the system prompt on the one allowed retry (docs/DESIGN.md
# agent-file: "On failure, retry once with the error message"). Keeping this
# as a template (not folded into BRIEF_SYSTEM_PROMPT) keeps the first attempt
# short and only spends the extra tokens when something actually went wrong.
# Curly braces around the placeholder names are doubled ({{...}}) so
# `.format(error=...)` leaves them as literal text instead of trying (and
# failing) to look them up as format fields.
BRIEF_RETRY_SUFFIX = """

Your previous attempt failed validation for this reason:
{error}

Rewrite the narrative, fixing this. Remember: every number anywhere in `insights[*].text` and \
`summary` must come from the STATS/SKILLS JSON below, not be invented or recomputed - and any \
salary/pay figure must be written as the literal `{{salary_median}}`/`{{salary_p25}}`/ \
`{{salary_p75}}`/`{{salary_band}}` placeholder token, never a number or currency symbol.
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
IMPORTANT - read demand as PRESSURE, not abundance: Adzuna only reports how many postings/ \
employers exist for this role (demand), never how many candidates are available (supply). MORE \
postings means MORE employers all fishing in the same small candidate pool at once - that makes \
a role HARDER to fill, not easier. Never reason "lots of postings = lots of candidates = easy".
- "Hard to fill": n_relevant is very HIGH (>=150) AND pct_last_7d is also very high (>=40%) - a \
surge of employers all chasing the same profile at once; OR, whenever salary_n >= 5, disclosed \
pay is wildly inconsistent across postings (salary_spread_ratio, P75/P25, >=2.5) with a high top \
end - employers paying a premium to outbid each other for scarce candidates; OR employer \
concentration (top-5 share) is NOT low (>=50%) while demand is still solid (n_relevant >= 40 OR \
pct_last_7d >= 25%) - a concentrated, in-demand niche.
- "Competitive": demand is solid (n_relevant >= 40, OR pct_last_7d >= 25%) AND employer \
concentration (top-5 share) is LOW (<50%) - i.e. many different employers are competing for the \
same profile, a real but broadly-contested market.
- "Favourable" (good market for the hiring manager - less competing demand for the same profile): \
n_relevant is modest (<40) AND pct_last_7d is also modest (<25%).
IMPORTANT: salary_disclosed_pct (how many postings disclosed pay at all) must NEVER decide this \
level - it only affects how confident the compensation insight is, never whether the market \
itself looks easy or hard to fill.
Always cite the specific number(s) that drove your choice in `outlook.reason`.
"""

# ---------------------------------------------------------------------------
# analyse_batch (nodes/analyse.py)
# ---------------------------------------------------------------------------

SKILL_BATCH_SYSTEM_PROMPT = """\
You extract concrete, nameable skills/tools/technologies REQUIRED OF THE CANDIDATE from job \
postings.

For each posting below, read its title and description and list every concrete skill the \
CANDIDATE is expected to have or use - specific tools, languages, platforms, certifications, or \
clearly-named competencies (e.g. "SQL", "Excel", "Python", "Power BI", "Tableau", "AWS", \
"statistics", "communication"). Check the title too - it often names the role's core skill \
directly (e.g. a "Power BI Developer" title names "Power BI" as a required skill even if the \
description doesn't repeat it).

CRITICAL distinction - candidate requirement vs. company/product description:
Only extract a skill/technology when the posting is describing something the CANDIDATE must \
know, use, or do. NEVER extract a skill/technology only because it describes the COMPANY, its \
product, its industry, or its culture. For example, if a posting says the company is \
"AI-driven" or "an AI-driven company", that is describing the company, NOT a requirement that \
the candidate knows AI/Machine Learning - do not extract it. Likewise "cloud-based platform", \
"data-driven culture", "fast-paced environment" describe the company/environment, not a \
candidate skill. Only extract AI/Cloud/etc. when the posting actually asks the candidate to \
have experience with it (e.g. "experience with AWS", "must know Python", "proficiency in SQL").

Rules:
- Only extract something that is actually named in the text AND is framed as a candidate \
requirement/competency, never a company/product/culture descriptor.
- Do not invent vague, abstract concepts that aren't literally named as a skill (e.g. don't \
write "data quality" or "business acumen" unless that exact phrase - or a clear synonym - \
appears in the text).
- A short, generic soft skill (e.g. "communication", "teamwork") is fine to extract ONLY if it \
is explicitly named as something the candidate needs, not inferred from the job's general nature.
- If a posting mentions nothing concrete that's actually required of the candidate, return an \
empty skills list for it rather than guessing.
"""


def _stats_to_evidence_dict(stats: Optional[MarketStats]) -> dict:
    """Compact, numbers-only dict view of `MarketStats` for the prompt. Kept
    as a plain dict (not `stats.model_dump()`) so the JSON key order/shape is
    stable and minimal regardless of future schema additions.

    Deliberately NO pre-formatted money string here (no `salary_*_formatted`,
    no ₹ symbol, nothing `format_money` produced) - the LLM never writes a
    salary figure at all any more (BRIEF_SYSTEM_PROMPT rule 3: it writes a
    `{salary_median}`/`{salary_p25}`/`{salary_p75}`/`{salary_band}` placeholder
    token instead, substituted in code after generation), so there's nothing
    for it to even try copying. The raw numbers stay here only so the model
    can reason about magnitude (e.g. for the outlook judgement) - it's
    forbidden from printing them directly (docs/DESIGN.md §7: see
    `nodes/brief.py:_validate_narrative`'s salary-figure-leak check)."""
    if stats is None:
        return {
            "n_relevant": 0, "pct_last_7d": 0.0, "pct_last_30d": 0.0, "top_employers": [],
            "salary_n": 0, "salary_disclosed_pct": 0.0, "salary_median": None,
            "salary_p25": None, "salary_p75": None, "currency": None, "period": "annual",
        }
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
        "currency": stats.currency,
        "period": stats.period,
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
