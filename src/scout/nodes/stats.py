"""compute_stats: every number in `MarketStats`, computed in pure Python.

docs/DESIGN.md's golden rule for Phase 3: "No LLM touches numbers." This module
makes zero LLM calls — it only counts, sorts, and does arithmetic on
`state["postings"]`. The the brief module's prompt is only ever allowed to narrate
the `MarketStats` this node produces, never recompute or override it.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Optional

from .. import config
from ..normalise import compute_salary_series, currency_for, is_salary_disclosed, percentile
from ..state import AgentState, EmployerCount, MarketStats, Posting

logger = logging.getLogger(__name__)


def _dedupe_by_id(postings: list[Posting]) -> list[Posting]:
    """Defensive re-dedupe by id. `collect_and_dedupe` (Phase 2)
    is the primary place this happens, but stats must never silently
    double-count a posting just because an upstream filter missed a
    duplicate — this node owns the numbers, so it owns this guarantee too."""
    seen: set[str] = set()
    unique: list[Posting] = []
    for p in postings:
        if p.id in seen:
            continue
        seen.add(p.id)
        unique.append(p)
    return unique


def _parse_created(raw: str) -> Optional[datetime]:
    """Best-effort ISO 8601 parse; malformed/missing dates are logged and
    simply excluded from the recency counts rather than crashing the node
    (docs/DESIGN.md §7: never raise out of a node for bad external data)."""
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        logger.warning("compute_stats: unparsable `created` date %r, excluded from recency stats", raw)
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _pct_within_days(postings: list[Posting], now: datetime, days: int) -> float:
    if not postings:
        return 0.0
    cutoff = now - timedelta(days=days)
    n_within = 0
    for p in postings:
        dt = _parse_created(p.created)
        if dt is not None and cutoff <= dt <= now:
            n_within += 1
    return round(100 * n_within / len(postings), 1)


def compute_stats(state: AgentState) -> dict:
    """Pure-Python MarketStats computation. Returns only the changed keys
    (`stats`, `assumptions`) per docs/DESIGN.md §7's node convention."""
    postings = _dedupe_by_id(state["postings"])
    assumptions: list[str] = list(state.get("assumptions", []))
    n = len(postings)

    now = datetime.now(timezone.utc)
    pct_7d = _pct_within_days(postings, now, 7)
    pct_30d = _pct_within_days(postings, now, 30)

    employer_counts = Counter(p.company.strip() for p in postings if p.company and p.company.strip())
    top_employers = [EmployerCount(name=name, count=count) for name, count in employer_counts.most_common(5)]

    request = state["request"]
    currency = request.currency or currency_for(request.country)

    disclosed = [p for p in postings if is_salary_disclosed(p)]
    salary_disclosed_pct = round(100 * len(disclosed) / n, 1) if n else 0.0

    predicted_n = sum(
        1 for p in postings if p.salary_is_predicted and (p.salary_min is not None or p.salary_max is not None)
    )
    if predicted_n:
        assumptions.append(
            f"Excluded {predicted_n} source-predicted salary figure(s) (not employer-disclosed) from "
            "all salary stats."
        )

    annual_values, salary_notes = compute_salary_series(postings, currency)
    assumptions.extend(salary_notes)
    salary_n = len(annual_values)

    salary_median = salary_p25 = salary_p75 = None
    reported_currency: Optional[str] = currency
    if salary_n < config.SALARY_MIN_DISCLOSURES:
        reported_currency = None
        assumptions.append(
            f"Only {salary_n} posting(s) disclosed employer-provided pay (fewer than the "
            f"{config.SALARY_MIN_DISCLOSURES} needed); salary_median/p25/p75 withheld rather than "
            "reported on too little evidence (salary_n and salary_disclosed_pct are still reported)."
        )
    else:
        sorted_values = sorted(annual_values)
        salary_median = round(percentile(sorted_values, 50), 2)
        salary_p25 = round(percentile(sorted_values, 25), 2)
        salary_p75 = round(percentile(sorted_values, 75), 2)

    stats = MarketStats(
        n_relevant=n,
        pct_last_7d=pct_7d,
        pct_last_30d=pct_30d,
        top_employers=top_employers,
        salary_n=salary_n,
        salary_disclosed_pct=salary_disclosed_pct,
        salary_median=salary_median,
        salary_p25=salary_p25,
        salary_p75=salary_p75,
        currency=reported_currency,
        period="annual",
    )
    return {"stats": stats, "assumptions": assumptions}
