"""Normalisation helpers shared across nodes.

Owned jointly: search module's dedupe functions (Phase 2, postings
id/title+company+city dedup) live here too — analysis module (Phase 3) only
adds the salary- and skill-normalisation functions below. If you're looking
for posting dedupe, it's elsewhere in this file; don't remove it when editing.

docs/DESIGN.md's golden rule for this module: "No LLM touches numbers." Every
function below is pure Python — the LLM only ever supplies the *raw* skill
strings (via analyse_batch); turning those into canonical, comparable names,
and turning raw salary numbers into one comparable annual figure, is
deliberately code, not a model call, so every number in the brief can be
traced back to an auditable rule instead of a model's whim.
"""

from __future__ import annotations

import math
import re
from typing import Literal, Optional

from . import config
from .state import Posting

# ---------------------------------------------------------------------------
# Salary normalisation
# ---------------------------------------------------------------------------

# Adzuna (and most aggregators) scope a search to one country, and return a
# bare salary number in that country's local currency with no currency field
# on the posting itself — so "currency" is a property of the *request*
# (country searched), not of each individual `Posting`. This is a small,
# static map rather than a live FX/locale service because we only ever need
# it to label a number we already computed, never to convert between
# currencies (docs/DESIGN.md: no off-the-shelf market-data product as core logic).
CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD",
    "de": "EUR", "sg": "SGD", "fr": "EUR", "nl": "EUR", "nz": "NZD",
}


def currency_for(country: Optional[str]) -> str:
    """Best-effort currency code for a country; USD is the fallback simply
    because it's the most common denominator in the markets this tool
    targets, not because it's ever guessed at random — country should
    normally be known by the time compute_stats runs (plan_search requires it)."""
    if not country:
        return "USD"
    return CURRENCY_BY_COUNTRY.get(country.lower(), "USD")


def is_salary_disclosed(posting: Posting) -> bool:
    """Employer-disclosed pay only.

    docs/DESIGN.md §3 is explicit: "`salary_is_predicted=1` counts as NOT
    disclosed". A source's own machine-learning salary *guess* dressed up as
    a number is exactly the kind of invented figure this project refuses to
    present as fact, so it's excluded before it ever reaches a stat.
    """
    if posting.salary_is_predicted:
        return False
    return posting.salary_min is not None or posting.salary_max is not None


def disclosed_salary_point(posting: Posting) -> Optional[float]:
    """Single raw (pre-annualisation) salary figure for a posting, or None if
    not disclosed. Midpoint of min/max when both given, else whichever one
    exists — a posting with only one bound still carries real signal and
    dropping it entirely would waste disclosed evidence."""
    if not is_salary_disclosed(posting):
        return None
    lo, hi = posting.salary_min, posting.salary_max
    if lo is not None and hi is not None:
        return (lo + hi) / 2
    return lo if lo is not None else hi


def annualise_salary(value: float, currency: str) -> tuple[float, Literal["hourly", "monthly", "annual"]]:
    """Classify + annualise one raw disclosed salary figure.

    Aggregated job postings give a bare number with no explicit pay period,
    so the period has to be *inferred* from magnitude (docs/DESIGN.md §3's fixed
    breakpoints, kept in `config.py` so they're defensible in one place):

    - value < SALARY_HOURLY_CUTOFF (500): almost certainly an hourly rate —
      no plausible annual or monthly salary in any of our target currencies
      is quoted that low, so x2080 (40hrs/week x 52 weeks).
    - SALARY_HOURLY_CUTOFF <= value < SALARY_MONTHLY_CUTOFF (20,000), and the
      currency is NOT INR: almost certainly a monthly figure, so x12. INR is
      excluded from this band deliberately — Indian salaries are commonly
      quoted as an annual rupee figure (e.g. lakhs/year) that can easily fall
      in this same numeric band, so applying the same rule to INR would
      wrongly 12x a perfectly good annual number.
    - otherwise: already annual, left as-is.
    """
    if value < config.SALARY_HOURLY_CUTOFF:
        return value * 2080, "hourly"
    if currency.upper() != "INR" and value < config.SALARY_MONTHLY_CUTOFF:
        return value * 12, "monthly"
    return value, "annual"


def percentile(sorted_values: list[float], pct: float) -> float:
    """Linear-interpolation percentile (the same convention numpy's default
    'linear' method uses), shared by the IQR outlier fence below and
    compute_stats's own P25/median/P75 so both use one consistent definition
    of "quartile" rather than two percentile methods silently disagreeing."""
    if not sorted_values:
        raise ValueError("percentile() requires at least one value")
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_values[int(k)]
    return sorted_values[f] * (c - k) + sorted_values[c] * (k - f)


def drop_iqr_outliers(values: list[float]) -> tuple[list[float], int]:
    """Drop values outside 1.5x IQR (classic Tukey fence) so a handful of
    mis-tagged or bogus disclosed figures can't drag the reported
    median/P25/P75 off what the bulk of the market is actually paying.
    Needs at least 4 points to even define quartiles meaningfully; below that
    we keep everything rather than let a near-empty sample "outlier" itself
    down to nothing."""
    if len(values) < 4:
        return list(values), 0
    s = sorted(values)
    q1, q3 = percentile(s, 25), percentile(s, 75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = [v for v in values if lo <= v <= hi]
    return kept, len(values) - len(kept)


def compute_salary_series(postings: list[Posting], currency: str) -> tuple[list[float], list[str]]:
    """End-to-end disclosed-salary pipeline for compute_stats: collect every
    disclosed raw point, annualise it, then drop IQR outliers.

    Returns (annual values ready for median/P25/P75, human-readable
    assumption notes) — docs/DESIGN.md requires every normalisation decision
    (how many were converted, how many dropped) to be logged to
    `assumptions`, not applied silently.
    """
    hourly_n = monthly_n = 0
    raw_annual: list[float] = []
    for posting in postings:
        point = disclosed_salary_point(posting)
        if point is None:
            continue
        value, period = annualise_salary(point, currency)
        if period == "hourly":
            hourly_n += 1
        elif period == "monthly":
            monthly_n += 1
        raw_annual.append(value)

    notes: list[str] = []
    if hourly_n:
        notes.append(
            f"Treated {hourly_n} disclosed salary figure(s) under {config.SALARY_HOURLY_CUTOFF} as "
            "hourly rates and annualised them (x2080)."
        )
    if monthly_n:
        notes.append(
            f"Treated {monthly_n} disclosed non-INR salary figure(s) between {config.SALARY_HOURLY_CUTOFF} "
            f"and {config.SALARY_MONTHLY_CUTOFF} as monthly and annualised them (x12)."
        )

    filtered, n_dropped = drop_iqr_outliers(raw_annual)
    if n_dropped:
        notes.append(
            f"Dropped {n_dropped} disclosed salary outlier(s) outside 1.5x IQR before computing "
            "median/P25/P75."
        )
    return filtered, notes


# ---------------------------------------------------------------------------
# Skill alias normalisation
# ---------------------------------------------------------------------------

# Canonical display name for each known raw/aliased skill string (lowercase,
# whitespace-collapsed key -> the name we want to show in the brief). Not
# exhaustive by design — merge_analysis falls back to a deterministic
# title-case of anything unmapped so unknown skills still merge sensibly
# across postings, just without a hand-picked display name.
SKILL_ALIASES: dict[str, str] = {
    # Databases
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL",
    "mysql": "MySQL",
    "ms sql": "SQL Server", "sql server": "SQL Server", "mssql": "SQL Server", "t-sql": "SQL Server",
    "mongo": "MongoDB", "mongodb": "MongoDB",
    "nosql": "NoSQL",
    "redshift": "Amazon Redshift", "amazon redshift": "Amazon Redshift",
    "snowflake": "Snowflake",
    "bigquery": "BigQuery", "big query": "BigQuery",
    # Languages
    "js": "JavaScript", "javascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "py": "Python", "python": "Python",
    "java": "Java",
    "sql": "SQL",
    # Web / frameworks
    "react": "React", "reactjs": "React", "react.js": "React",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "django": "Django",
    "flask": "Flask",
    "graphql": "GraphQL",
    "rest": "REST API", "rest api": "REST API", "restful": "REST API", "restful api": "REST API",
    "html": "HTML", "html5": "HTML",
    "css": "CSS",
    # Cloud / infra
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "Google Cloud", "google cloud platform": "Google Cloud", "google cloud": "Google Cloud",
    "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "docker": "Docker",
    "ci/cd": "CI/CD", "cicd": "CI/CD",
    "devops": "DevOps",
    "linux": "Linux",
    # Data / ML
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "ai": "Artificial Intelligence", "artificial intelligence": "Artificial Intelligence",
    "nlp": "NLP", "natural language processing": "NLP",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "spark": "Apache Spark", "apache spark": "Apache Spark", "pyspark": "PySpark",
    "airflow": "Airflow", "apache airflow": "Airflow",
    "etl": "ETL",
    # BI / analytics tools
    "power bi": "Power BI", "powerbi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel",
    # Practices / misc
    "git": "Git", "github": "GitHub",
    "scrum": "Scrum", "agile": "Agile",
    "jira": "Jira",
}

_WHITESPACE_RE = re.compile(r"\s+")

# Longest-first so a multi-word alias (e.g. "power bi") matches before a
# hypothetical shorter substring would, and so a shorter alias doesn't shadow
# a longer one that contains it.
_SKILL_KEYWORDS = sorted(set(SKILL_ALIASES.keys()), key=len, reverse=True)

# A keyword immediately followed by one of these suffixes is almost always
# describing the COMPANY or its product/culture, not a skill required of the
# candidate (e.g. "an AI-driven company", "our cloud-powered platform") -
# never a genuine "you must know X" requirement, so these matches are
# excluded via the negative lookahead below. Deliberately narrow (just the
# two clearest, most unambiguous patterns) rather than also excluding
# "-based"/"-focused"/"-first"/etc., which are used in genuine requirement
# phrasing too (e.g. "AWS-based deployment experience required") and would
# risk silently dropping a real skill mention.
_COMPANY_DESCRIPTOR_SUFFIXES = ("driven", "powered")
_NOT_COMPANY_DESCRIPTOR = r"(?!-(?:" + "|".join(_COMPANY_DESCRIPTOR_SUFFIXES) + r")\b)"
_SKILL_KEYWORD_PATTERNS = [
    (kw, re.compile(rf"\b{re.escape(kw)}\b{_NOT_COMPANY_DESCRIPTOR}")) for kw in _SKILL_KEYWORDS
]


def extract_keyword_skills(text: str) -> list[str]:
    """Deterministic keyword pass over `text` using every known `SKILL_ALIASES`
    key, run as a safety net merged alongside the skills LLM's own extraction
    (`nodes/analyse.py:analyse_batch`) so a well-known tool is never missed
    just because a short/truncated description snippet gave the model too
    little to work with. Returns raw alias keys (not yet canonicalised);
    callers run them through `canonical_skill` like any LLM-extracted skill.

    Only extracts skills required of the CANDIDATE, never a word that's
    merely describing the company/product/culture (docs/DESIGN.md §7's
    candidate-only distinction) - see `_COMPANY_DESCRIPTOR_SUFFIXES` above for
    the (narrow, deliberately conservative) pattern this filters out.
    """
    text_low = text.lower()
    found: list[str] = []
    for kw, pattern in _SKILL_KEYWORD_PATTERNS:
        if kw in found:
            continue
        if pattern.search(text_low):
            found.append(kw)
    return found


def canonical_skill(raw: str) -> str:
    """Map one raw skill string (as the skills LLM extracted it) to a single
    canonical display name.

    Known variants (Postgres/PostgreSQL, JS/JavaScript, Power BI/PowerBI, ...)
    collapse onto the same display string via `SKILL_ALIASES` so they count
    as one market signal instead of splitting it across near-duplicates.
    Anything not in the map is still canonicalised deterministically
    (whitespace-collapsed, title-cased) so repeated unmapped skills across
    postings still merge with each other, just without a hand-picked name.
    """
    key = _WHITESPACE_RE.sub(" ", raw.strip().lower())
    if not key:
        return ""
    if key in SKILL_ALIASES:
        return SKILL_ALIASES[key]
    return key.title()


# ---------------------------------------------------------------------------
# Posting dedupe (search module, Phase 2)
# ---------------------------------------------------------------------------
# Two independent reasons the same real-world job can appear more than once in
# `postings`: (1) Adzuna returns the exact same listing (same `id`) for more
# than one title variant/page we searched, and (2) the same job is reposted
# under a *new* id (common on aggregators) — caught by a looser
# (title, company, city) match. Both passes run in `dedupe_postings`, in that
# order, so collect_and_dedupe can call one function and get a fully deduped
# list back.

_CITY_SPLIT_RE = re.compile(r",")


def posting_key(posting: Posting) -> tuple[str, str, str]:
    """Normalised (title, company, city) key for the second dedupe pass.

    Only the first comma-separated segment of `location` is used as "city":
    Adzuna's `location.display_name` is usually "City, Region"/"City, State",
    and two postings for the same job at the same company in the same city
    shouldn't be treated as different postings just because one listing
    included a region suffix and another didn't.
    """
    city = _CITY_SPLIT_RE.split(posting.location, maxsplit=1)[0].strip().lower() if posting.location else ""
    return (posting.title.strip().lower(), posting.company.strip().lower(), city)


def dedupe_postings(postings: list[Posting]) -> list[Posting]:
    """`id` dedupe first (same posting returned twice by different queries),
    then `(title, company, city)` dedupe (same job reposted under a new id).
    First occurrence wins both passes, so earlier results (page 1 over page 2,
    first title variant over a later one) are the copy that's kept.
    """
    by_id: dict[str, Posting] = {}
    for p in postings:
        if p.id not in by_id:
            by_id[p.id] = p

    seen_keys: set[tuple[str, str, str]] = set()
    deduped: list[Posting] = []
    for p in by_id.values():
        key = posting_key(p)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduped.append(p)
    return deduped
