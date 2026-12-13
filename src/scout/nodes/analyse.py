"""Batched skill extraction: fan_out -> analyse_batch (xN, via Send) -> merge_analysis.

docs/DESIGN.md's golden rule for this phase: the LLM only ever extracts skills
from text it's shown; every count/percentage/merge decision downstream is
pure Python (`merge_analysis`). Batching (BATCH_SIZE postings per call) keeps
each `analyse_batch` prompt small regardless of how many postings were
fetched (docs/DESIGN.md §2: "Batch analysis when postings > 200 (we batch always,
~100 per batch)" — raised from an earlier 40 in the quota-efficiency pass, so
a typical run's skill extraction costs one LLM call, not several).
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from .. import config
from ..llm import ModelConfigError, QuotaExhaustedError, structured
from ..normalise import canonical_skill, extract_keyword_skills
from ..prompts import SKILL_BATCH_SYSTEM_PROMPT
from ..state import AgentState, Posting, PostingSkills, SkillBatch, SkillCount

logger = logging.getLogger(__name__)

# A cheap, independent sanity check on the extraction pipeline above: a
# direct keyword count over the raw descriptions, logged (not asserted)
# so a human can eyeball whether the LLM+keyword extraction's own counts
# are in the right ballpark - if e.g. "12 of 60 mention SQL" gets logged but
# the final SkillCount for SQL says n_postings=2, that's a sign something
# upstream (truncation, a bad batch) silently under-counted.
_SQL_RE = re.compile(r"\bsql\b", re.IGNORECASE)
_EXCEL_RE = re.compile(r"\bexcel\b", re.IGNORECASE)


def _log_skill_sanity_check(postings: list[Posting]) -> None:
    n = len(postings)
    if not n:
        return
    sql_n = sum(1 for p in postings if _SQL_RE.search(p.description or ""))
    excel_n = sum(1 for p in postings if _EXCEL_RE.search(p.description or ""))
    logger.info("%d of %d descriptions mention SQL, %d mention Excel", sql_n, n, excel_n)

# Always surfaced in run notes (nodes/brief.py's RunNotes.assumptions): Adzuna
# truncates `description` to ~500 chars server-side, and `_compact` below
# shortens it further, so every skill share this pipeline reports is a lower
# bound - a skill mentioned only past the cutoff is invisible to both the LLM
# and the keyword pass.
TRUNCATED_DESCRIPTION_ASSUMPTION = (
    "Adzuna returns truncated descriptions (~500 chars); skill shares are a lower bound."
)

# Descriptions are truncated before they ever reach the LLM so each batch
# prompt stays small and cheap regardless of how verbose a source posting is
# (docs/DESIGN.md §7: "keep LLM inputs small").
DESCRIPTION_SNIPPET_CHARS = 600


def _chunks(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)] if items else []


def _compact(posting: Posting) -> dict:
    """Shrink a posting to exactly what the skills LLM needs: id, title, and
    a short description snippet. Never send company/salary/url — the model
    has no business touching numbers, and smaller prompts are cheaper/safer
    against context limits (docs/DESIGN.md §7)."""
    return {
        "id": posting.id,
        "title": posting.title,
        "description": (posting.description or "")[:DESCRIPTION_SNIPPET_CHARS],
    }


def fan_out(state: AgentState) -> list[Send]:
    """Conditional-edge router (not a graph node itself): splits postings
    into BATCH_SIZE-sized chunks and dispatches one `Send("analyse_batch",
    ...)` per chunk, so N postings cost ceil(N/BATCH_SIZE) LLM calls, not N
    and not 1 giant one. Returning a list of `Send` objects from a
    conditional-edge function is the standard LangGraph map-reduce pattern.

    Edge case: zero postings still dispatches exactly one *empty* batch
    (rather than returning `[]`, which would dead-end the graph before
    `merge_analysis`/`write_brief`/`render` ever run) — `analyse_batch`
    handles an empty batch by returning an empty `SkillBatch` with a note.
    """
    postings = state["postings"]
    role = state["request"].role
    chunks = _chunks(postings, config.BATCH_SIZE)
    if not chunks:
        return [Send("analyse_batch", {"batch": [], "role": role})]
    return [
        Send("analyse_batch", {"batch": [_compact(p) for p in chunk], "role": role})
        for chunk in chunks
    ]


def _build_prompt(role: str, batch: list[dict]) -> str:
    """One line per posting, in a format both a real Gemini call and this
    project's deterministic mock filler (`llm._fill_skill_batch`) can parse."""
    lines = [
        f"Role context: {role}",
        "For each posting below, extract the concrete skills/tools/technologies it mentions.",
        "",
    ]
    for item in batch:
        lines.append(f"id={item['id']} | title={item['title']} | description={item['description']}")
    return "\n".join(lines)


_EMPTY_BATCH_NOTE = "empty batch (no postings to analyse)"


def _merge_skills(llm_skills: list[str], keyword_skills: list[str]) -> list[str]:
    """Union of what the LLM extracted and what the deterministic keyword
    pass found, de-duplicated case-insensitively while preserving first-seen
    order (LLM first, so its phrasing wins when both found the same tool)."""
    seen: set[str] = set()
    merged: list[str] = []
    for skill in [*llm_skills, *keyword_skills]:
        key = skill.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(skill)
    return merged


def analyse_batch(batch_state: dict) -> dict:
    """One Send() invocation: structured-output call for `SkillBatch` over a
    single batch of compact posting dicts, merged with a deterministic
    keyword pass over the same title+description text (`normalise.
    extract_keyword_skills`) so a common tool is never missed just because a
    short/truncated snippet gave the LLM too little to work with.

    Never silently returns empty: even if the LLM call fails outright
    (missing structured-output runnable, LLM error, bad output type), the
    keyword pass alone still populates `items` — only the *LLM's* contribution
    is lost, and that's recorded in `note` (surfaced in run notes/api_errors
    by `merge_analysis`), matching docs/DESIGN.md §7's "never raise out of a node
    for an external-call failure".
    """
    batch: list[dict] = batch_state.get("batch", [])
    role: str = batch_state.get("role", "")

    if not batch:
        return {"batch_results": [SkillBatch(items=[], note=_EMPTY_BATCH_NOTE)]}

    keyword_skills_by_id = {
        item["id"]: extract_keyword_skills(f"{item['title']} {item['description']}") for item in batch
    }

    llm = structured(SkillBatch)
    llm_result: SkillBatch | None = None
    note: str | None = None
    if llm is None:
        note = f"structured-output runnable unavailable for a batch of {len(batch)} posting(s); used keyword-only extraction"
    else:
        try:
            invoked = llm.invoke(
                [SystemMessage(content=SKILL_BATCH_SYSTEM_PROMPT), HumanMessage(content=_build_prompt(role, batch))]
            )
        except (QuotaExhaustedError, ModelConfigError):
            raise
        except Exception as exc:
            logger.warning(
                "analyse_batch: structured call failed for a batch of %d posting(s) (%s)",
                len(batch), exc, exc_info=config.DEBUG_LOGS,
            )
            note = f"LLM call failed for a batch of {len(batch)} posting(s); used keyword-only extraction"
        else:
            if isinstance(invoked, SkillBatch):
                llm_result = invoked
            else:
                # Defensive: a misbehaving structured-output runnable returning
                # the wrong type must not propagate a crash into the graph.
                logger.warning("analyse_batch: structured call returned %r, expected SkillBatch", type(invoked))
                note = f"LLM returned an unexpected type for a batch of {len(batch)} posting(s); used keyword-only extraction"

    llm_skills_by_id: dict[str, list[str]] = {}
    if llm_result is not None:
        for item in llm_result.items:
            llm_skills_by_id[item.posting_id] = item.skills
        if llm_result.note:
            note = llm_result.note

    merged_items = [
        PostingSkills(
            posting_id=item["id"],
            skills=_merge_skills(llm_skills_by_id.get(item["id"], []), keyword_skills_by_id.get(item["id"], [])),
        )
        for item in batch
    ]
    return {"batch_results": [SkillBatch(items=merged_items, note=note)]}


def merge_analysis(state: AgentState) -> dict:
    """Pure-Python merge of every `SkillBatch` into the top-15 `SkillCount`
    list: normalise each raw skill via the alias map, then count a skill at
    most once per *posting* (a set per posting) so a skill repeated several
    times in one description can't inflate its count.

    Also tallies batch failures (anything noted other than a deliberately
    empty batch) into both `assumptions` ("skills from N of M batches") and
    `api_errors`, and always records the fixed truncated-description caveat
    (`TRUNCATED_DESCRIPTION_ASSUMPTION`) — every skill share this run reports
    is a lower bound, not just when something failed.
    """
    batches: list[SkillBatch] = state.get("batch_results", [])
    assumptions: list[str] = list(state.get("assumptions", []))
    api_errors: list[str] = list(state.get("api_errors", []))

    _log_skill_sanity_check(state.get("postings", []))

    total_batches = len(batches)
    failed_batches = 0
    for batch in batches:
        if batch.note and batch.note != _EMPTY_BATCH_NOTE:
            failed_batches += 1
            assumptions.append(f"analyse_batch: {batch.note}")
            api_errors.append(f"analyse_batch: {batch.note}")

    if total_batches:
        assumptions.append(TRUNCATED_DESCRIPTION_ASSUMPTION)
    if failed_batches:
        assumptions.append(
            f"Skill extraction via LLM succeeded for {total_batches - failed_batches} of {total_batches} "
            "batch(es); the rest fell back to keyword-only extraction."
        )

    postings_by_skill: dict[str, set[str]] = defaultdict(set)
    for batch in batches:
        for item in batch.items:
            seen_in_posting: set[str] = set()
            for raw_skill in item.skills:
                name = canonical_skill(raw_skill)
                if not name or name in seen_in_posting:
                    continue
                seen_in_posting.add(name)
                postings_by_skill[name].add(item.posting_id)

    stats = state.get("stats")
    denom = stats.n_relevant if stats is not None else len(state.get("postings", []))
    denom = denom or 1  # guard against a literal 0 denominator, never meant to assert "0% of 0"

    ranked = sorted(postings_by_skill.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    top15 = [
        SkillCount(name=name, n_postings=len(posting_ids), pct=round(100 * len(posting_ids) / denom, 1))
        for name, posting_ids in ranked[:15]
    ]

    return {"skills": top15, "assumptions": assumptions, "api_errors": api_errors}
