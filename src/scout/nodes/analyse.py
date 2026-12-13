"""Batched skill extraction: fan_out -> analyse_batch (xN, via Send) -> merge_analysis.

docs/DESIGN.md's golden rule for this phase: the LLM only ever extracts skills
from text it's shown; every count/percentage/merge decision downstream is
pure Python (`merge_analysis`). Batching (BATCH_SIZE postings per call) keeps
each `analyse_batch` prompt small regardless of how many postings were
fetched (docs/DESIGN.md §2: "Batch analysis when postings > 200 (we batch always,
~40 per batch)").
"""

from __future__ import annotations

import logging
from collections import defaultdict

from langgraph.types import Send

from .. import config
from ..llm import structured
from ..normalise import canonical_skill
from ..state import AgentState, Posting, SkillBatch, SkillCount

logger = logging.getLogger(__name__)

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


def analyse_batch(batch_state: dict) -> dict:
    """One Send() invocation: structured-output call for `SkillBatch` over a
    single batch of compact posting dicts. Never crashes the run — any
    failure (missing structured-output runnable, LLM error, bad output)
    degrades to an empty `SkillBatch` plus an explanatory `note`, matching
    docs/DESIGN.md §7's "never raise out of a node for an external-call failure".
    """
    batch: list[dict] = batch_state.get("batch", [])
    role: str = batch_state.get("role", "")

    if not batch:
        return {"batch_results": [SkillBatch(items=[], note="empty batch (no postings to analyse)")]}

    llm = structured(SkillBatch)
    if llm is None:
        return {
            "batch_results": [
                SkillBatch(items=[], note=f"structured-output runnable unavailable for a batch of {len(batch)} posting(s)")
            ]
        }

    try:
        result = llm.invoke(_build_prompt(role, batch))
    except Exception:
        logger.exception("analyse_batch: structured call failed for a batch of %d posting(s)", len(batch))
        return {
            "batch_results": [
                SkillBatch(items=[], note=f"LLM call failed for a batch of {len(batch)} posting(s)")
            ]
        }

    if not isinstance(result, SkillBatch):
        # Defensive: a misbehaving structured-output runnable returning the
        # wrong type must not propagate a crash into the graph.
        logger.warning("analyse_batch: structured call returned %r, expected SkillBatch", type(result))
        return {"batch_results": [SkillBatch(items=[], note="LLM returned an unexpected type")]}

    return {"batch_results": [result]}


def merge_analysis(state: AgentState) -> dict:
    """Pure-Python merge of every `SkillBatch` into the top-15 `SkillCount`
    list: normalise each raw skill via the alias map, then count a skill at
    most once per *posting* (a set per posting) so a skill repeated several
    times in one description can't inflate its count.
    """
    batches: list[SkillBatch] = state.get("batch_results", [])
    assumptions: list[str] = list(state.get("assumptions", []))

    postings_by_skill: dict[str, set[str]] = defaultdict(set)
    for batch in batches:
        if batch.note:
            assumptions.append(f"analyse_batch: {batch.note}")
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

    return {"skills": top15, "assumptions": assumptions}
