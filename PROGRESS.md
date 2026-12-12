# PROGRESS.md

Live log of the unattended overnight run. Updated after every phase.

## Status: IN PROGRESS — started 2026-12-12

### Phase 0 — Setup
- requirements.txt, .gitignore, .env.example, folder skeleton: already present from earlier commit.
- scripts/check_keys.py: present, NOT run (no real keys, no live calls per CLAUDE.md §11).
- DECISIONS.md, PROGRESS.md created.

### Phase 1 — State + skeleton + HITL (graph-architect) — ✅ DONE
Files: `src/scout/config.py`, `state.py`, `llm.py`, `nodes/intake.py`, `nodes/clarify.py`,
`nodes/plan.py`, `graph.py`, `cli.py`, `tests/conftest.py`, `.gitignore` (+`runs/`).

Verified myself (not just taking the subagent's word):
- `python cli.py "Engineer, Texas"` → pauses with 2 targeted questions, resumes on the same
  thread after answers, final parsed request correct.
- `python cli.py "Data Analyst, Bangalore"` → no pause, parses role/location/country/currency
  correctly on the first pass.
- Two vague answers in a row (`n/a` x4) → clarify runs exactly twice (round cap respected), then
  proceeds with an explicit assumption logged explaining why it gave up waiting for clarity.
- No real network call anywhere (SCOUT_MODE defaults to "mock", no `.env` created).

Key decisions recorded in DECISIONS.md: D2 (loose-typed forward-reference state fields), D3 (mock
LLM structured-output + tool-call contract), D4 (keyword-based clarify routing), D5 (checkpoint
serializer allow-list).

Open issues handed to Phase 2/3 owners: `state.py`'s `stats`/`skills`/`batch_results`/`brief`
fields are `Any` pending their real Pydantic models; tools-engineer needs the `TOOL_SCRIPT`
mechanism in `llm.py` to script the agent⇄tool loop deterministically.

### Phase 2 — Search + tool loop + retry (tools-engineer) — ✅ DONE
Files: `src/scout/tools.py` (Adzuna client, mock+live, `@tool search_jobs`), `src/scout/nodes/fetch.py`
(`agent`, `collect_and_dedupe`, `broaden_plan`), `src/scout/normalise.py` (+dedupe functions, shared
file with Phase 3), `src/scout/graph.py` (real `agent`/`tools`/`collect_and_dedupe`/`broaden_plan`
nodes + `route_tool_calls`/`route_volume` conditional edges), `tests/fixtures/adzuna/*.json` (6 fixture
files incl. failure sentinels `__429__`/`__timeout__`/`__500__`/`__empty__`).

Verified myself, mock mode, directly through the compiled graph (not just the subagent's word):
- "Data Analyst, Bangalore" → 60 deduped/relevant postings, `fetch_attempts=1` (≥30 required — pass).
- "Welding Inspector, Loveland" (niche/small-town) → resumed clarify once, then broadened exactly
  twice (`fetch_attempts=3`), continued with 3 postings and 2 broaden-reason assumptions + 1
  give-up assumption, no crash, no infinite loop.
- `what="__429__"` sentinel (simulated dead API) → 2 entries in `api_errors`, 0 postings, run still
  reaches `compute_stats`/`render` without raising.
- `python cli.py "Data Analyst, Bangalore"` end-to-end through the real CLI — completes cleanly.
- `pytest -q` → 30 passed (unchanged from Phase 1/3's own tests; Phase 2 has no dedicated pytest
  file yet — qa-tester owns formalizing router/edge-case tests in Phase 5, using the fixtures and
  sentinels tools-engineer built).

Key decisions recorded in DECISIONS.md: D7 (cache keyed by thread_id), D8 (fetch_attempts
increments every pass), D9 (MAX_TOOL_CALLS bounds each pass, not the whole run), D11 (fan_out
empty-batch dispatch, shared with Phase 3).

### Phase 3 — Analysis (analysis-engineer) — ✅ DONE
Files: `src/scout/normalise.py` (+salary/skill functions), `src/scout/nodes/stats.py` (`compute_stats`,
pure Python), `src/scout/nodes/analyse.py` (`fan_out`/`analyse_batch`/`merge_analysis`), `src/scout/state.py`
(added `MarketStats`, `SkillBatch`, `SkillCount`, `EmployerCount`, `PostingSkills`; tightened the
Phase-1 `Any`-typed fields), `src/scout/llm.py` (`_SPECIAL_FILLERS["SkillBatch"]` for realistic mock
skill output), `src/scout/graph.py` (real `compute_stats`/`fan_out`/`analyse_batch`/`merge_analysis`
wiring via LangGraph's `Send` map-reduce pattern), `tests/fixtures/postings.json` (265 raw / 250
unique-id postings), `tests/test_normalise.py` (17 tests), `tests/test_stats.py` (13 tests).

Verified myself:
- `pytest -q` → 30 passed.
- Full 250-posting fixture flows through `compute_stats → fan_out → analyse_batch → merge_analysis`
  inside a real compiled LangGraph (not just unit-level function calls) with 7 parallel `Send`
  batches (40×6 + 25), no context/rate-limit errors, correct `operator.add` merge.
- Confirmed `MarketStats`/`SkillCount` shapes (documented for brief-writer in the subagent's report,
  folded into this file for continuity): `salary_n`/`salary_disclosed_pct` always populated even
  below the 5-posting disclosure threshold; `salary_median`/`p25`/`p75`/`currency` null below it;
  `skills` already sorted descending by `n_postings`, capped at 15.

Key decisions recorded in DECISIONS.md: D10 (salary_n always populated), D11 (fan_out empty-batch
dispatch).

### Phase 4 — Brief (brief-writer) — ✅ DONE
Files: `src/scout/schemas.py` (Insight/Recommendations/Outlook/RunNotes/MarketBrief, `confidence_for`),
`src/scout/prompts.py` (brief system prompt, outlook rubric, evidence builder), `src/scout/nodes/brief.py`
(`write_brief`: evidence → structured call → number validation → retry once → template fallback;
run_notes filled from state; confidence/n always overwritten post-generation), `src/scout/render.py`
(`render_brief` → Markdown, `save_brief` → brief.json + brief.md), `src/scout/state.py` (brief now
typed `Optional[MarketBrief]`), `src/scout/graph.py` (real `write_brief`/`render` nodes), `src/scout/llm.py`
(`_SPECIAL_FILLERS["MarketBrief"]`), `cli.py` (one-line wiring to `render.save_brief`).

Verified myself, end-to-end through the real CLI (not just the subagent's word):
- `python cli.py "Data Analyst, Bangalore"` → `runs/<ts>/brief.json` + `brief.md` written; inspected
  both directly. 4 insights covering demand/compensation/skills, confidence High/Medium correctly
  matching n=60/17/49/36 against the 30/10 thresholds, salary band "700000.0-863500.0 INR", outlook
  "Competitive" with a cited n_relevant/employer-share reason. Every number in every insight traces
  to `stats`/`skills`.
- `pytest -q` (via `python -m pytest`) → 30 passed, unchanged (Phase 4 adds no new test files —
  qa-tester's job in Phase 5).
- Niche case ("Welding Inspector, Loveland") → broadens twice as before, outlook correctly
  "Hard to fill" (n=3, 100% employer concentration), salary band "insufficient data".
- Forced-LLM-failure fallback → deterministic template brief, no crash (subagent's own verification;
  spot-checked the rubric/validation code by reading it).

Key decisions recorded in DECISIONS.md: D12 (outlook rubric, two code paths one rubric), D13
(number-validation scope + structural-label allowlist), D14 (schemas/state circular import fix),
D15 (noted: use `python -m pytest`, not bare `pytest` — left for qa-tester to decide on a fix).

Pipeline is now fully wired end-to-end, Phases 1-4, in mock mode, with no stub nodes remaining.

(Sections below filled in as each phase completes.)

## Blocked
(none currently — the earlier GitHub push block was resolved once the human owner installed the
Claude GitHub App; `claude/trusting-cori-rcedfe` is pushed through Phase 1. Will keep pushing after
each subsequent phase.)
