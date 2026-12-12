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

### Phase 5 — Robustness (qa-tester) — ✅ DONE, plus part of Phase 7
Files: `pytest.ini` (new), `tests/test_routers.py`, `tests/test_interrupt_resume.py`,
`tests/test_very_few_postings.py`, `tests/test_api_errors.py`, `tests/test_malformed_llm_output.py`,
`tests/test_salary_edge_cases.py` (all new), `tests/test_stats.py` (added one test, nothing else
touched). Total suite: 67 tests (37 new), all passing.

Verified myself:
- `python -m pytest -q` → 67 passed. `pytest -q` (bare) → also 67 passed, confirming the new
  `pytest.ini`'s `pythonpath = .` fix works.
- Spot-checked coverage against the agent's own table: routers (`route_clarity`, `route_volume`,
  `route_tool_calls`) each unit-tested directly with hand-built state; interrupt/resume test
  actually builds the compiled graph with `MemorySaver` and resumes via `Command(resume=...)` on
  the same `thread_id`; API failure sentinels (429/timeout/500) exercised both at the tool level
  and through a full-graph run that still produces a brief.

**Bug found by qa-tester, fixed by me (main agent)**: `src/scout/llm.py::_fill_market_brief` used
`if len(insights) < 4` instead of `while`, so the zero-postings mock case (0 skills) produced only
3 insights and raised a `ValidationError` inside the mock LLM. Never a user-visible crash (caught
by `write_brief`'s own fallback per CLAUDE.md §7), but a noisy traceback for an expected case.
Fixed (`if` → `while`, matching the real fallback template's own logic), verified directly: the
zero-postings case now produces exactly 4 insights with no exception. Recorded as D17 in DECISIONS.md.

### Phase 7 (partial) — Mock samples (qa-tester) — ✅ DONE for the mock portion
Per the overnight-run instructions (explicit override of qa-tester's own agent file, which assumes
real keys), both required samples were produced in `SCOUT_MODE=mock` by actually running
`python cli.py "..."` and copying its real output, under `samples/_mock/`:
- `clear_data_analyst_bangalore/` (brief.json, brief.md, run_log.txt)
- `ambiguous_engineer_texas/` (+ questions.md documenting the 2 clarify Q&As)

Verified no secrets anywhere under `samples/_mock/` (grepped for API key / token patterns — none
found, as expected since mock mode never reads `.env`). The real-keys sample runs and the
fresh-clone+check_keys verification remain for the human owner (see final section below).

Key decisions recorded in DECISIONS.md: D16 (pytest.ini fix), D17 (mock filler bug + fix).

### Phase 6 — Extras (graph-architect) — ✅ DONE (deployment skipped as instructed)
Files: `app.py` (new, Streamlit UI), `src/scout/graph.py` (`build_graph(store=None)`),
`src/scout/nodes/intake.py` (reads/writes country+currency pref via InMemoryStore),
`scripts/export_graph.py` (new), `docs/graph.mmd` (new, generated).

Verified myself:
- `pytest -q` → 67 passed, confirming `build_graph()` with no args (used by `cli.py` and every
  existing test) is unaffected by the new optional `store` parameter.
- `app.py` parses cleanly (`ast.parse`); subagent additionally verified `streamlit run app.py
  --server.headless true` starts and serves HTTP 200, and unit-verified the invoke/interrupt/resume
  branching logic directly (no browser available in this environment — honestly flagged as not
  click-tested, logic-tested only).
- `docs/graph.mmd` exists and matches CLAUDE.md §3's architecture diagram exactly (real compiled
  graph, not hand-drawn). No PNG: `mermaid.ink` isn't in this environment's network allowlist and
  no local renderer is installed — `scripts/export_graph.py` tries once, falls back immediately
  (no wasted retries). Human owner can run it again later with network access or a local
  Graphviz/mermaid-cli install.
- Pref store: confirmed directly (small script) that a country/currency learned from one request
  gets applied to a second request in the same process/user_id, resolving what would otherwise be
  an ambiguous-location clarify question.

**Fixed directly by me (main agent)**: a cosmetic Streamlit bug the subagent flagged but didn't
fix (not required to) — clarify-answer text input widgets reused the same key across rounds, so a
second clarify round's input field could show the first round's typed text. Added a
`clarify_round` counter and namespaced the widget keys by it. Verified `app.py` still parses and
`pytest -q` stays green after the change. Recorded as D21 in DECISIONS.md.

Key decisions recorded in DECISIONS.md: D18 (build_graph store param, backward compatible), D19
(pref keying/application rule), D20 (diagram as .mmd text, network-constrained), D21 (clarify key fix).

(Sections below filled in as each phase completes.)

## Blocked
(none currently — the earlier GitHub push block was resolved once the human owner installed the
Claude GitHub App; `claude/trusting-cori-rcedfe` is pushed through Phase 1. Will keep pushing after
each subsequent phase.)
