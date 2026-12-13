# Talent Market Scout Agent — Write-up

## Architecture

A LangGraph `StateGraph` over one typed `AgentState` (`src/scout/state.py`). Each stage has one job:

- **Understand the request:** `intake` → `assess_clarity` → `clarify` (pause) — resolve *what* and *where*.
- **Gather evidence:** `plan_search` → `agent` ⇄ `tools` (Adzuna `@tool` bound to Gemini) → `collect_and_dedupe` → `broaden_plan` (max 2 retries).
- **Compute numbers:** `compute_stats` (pure Python) and `fan_out` → `analyse_batch` (via `Send`) → `merge_analysis` for skills.
- **Write the brief:** `write_brief` → JSON + Markdown.

Two routing decisions live in the graph as conditional edges: **clarify or skip** (`route_clarity`) and **enough postings or broaden** (`route_volume`).

**Core rule: the LLM reads, Python counts.** Salary median/IQR, disclosure share, recency, employer concentration and confidence tags are all computed in code. The LLM only writes the narrative (`BriefNarrative`), and must use placeholders like `{salary_median}` that code replaces with formatted values. A validator rejects any number in the narrative that doesn't trace to the computed stats. A market brief used for hiring decisions must be auditable — every figure traces to real postings.

**Resilience:** an ordered model chain (`LLM_MODELS`) with automatic fallback; quota exhaustion and model-config errors stop the run with one clear message instead of producing a misleading brief; Adzuna responses are cached for 24h; a deterministic template brief is used if the LLM narrative fails validation.

## Human-in-the-loop

The pause is in `clarify()` (`nodes/clarify.py`). When `route_clarity` finds the role family or location ambiguous ("Engineer", "Texas"), `clarify` calls `interrupt({"questions": [...]})`, suspending the run. The graph uses a `MemorySaver` checkpointer keyed by `thread_id`; the CLI or Streamlit UI collects answers and resumes with `graph.invoke(Command(resume=answers), config)` on the same thread. Answers are merged safely: a discipline refines the role ("Software" + "Engineer" → "Software Engineer"), "Austin, USA" splits into city + country code, and vague answers never overwrite known fields. Optional details (seniority, skills, work mode) never trigger a pause. After 2 rounds, the agent proceeds with a logged assumption.

## Failure modes (found in live testing)

- **Free-tier quota is the binding constraint.** Gemini's free tier allows ~20 requests/day per model, and some model aliases (`gemini-flash-latest`) share one quota. A run uses ~7 calls, so heavy testing exhausts it quickly.
- **Gemini degenerated when writing formatted money** (endless whitespace mid-sentence at "median of ₹…"). Fixed by having the LLM emit placeholders and code insert salaries.
- **Adzuna returns ~500-character description snippets**, often company boilerplate, so skill shares are a lower bound and can over-weight company descriptors.
- **Salary disclosure is sparse in India** (~6% of Bangalore postings), so compensation insights are often Low confidence.
- **Relevance filtering is keyword-based**, so it can drop oddly titled relevant postings or keep off-topic ones sharing a word.
- **Salary period detection is a magnitude heuristic** (hourly/monthly/annual by value); values near cutoffs can be misclassified.
- **`MemorySaver` and the preference store are in-memory**, so a paused run or saved preference is lost on restart.

## What's next

- Fetch full job descriptions from a source that permits it, to get reliable skill counts.
- Persistent checkpointer (SQLite/Postgres) so paused runs survive restarts.
- A second HITL pause to approve/edit the search plan before fetching.
- LLM-assisted relevance check when keyword overlap is ambiguous.
- Hosted deployment with a paid LLM tier to remove quota limits.