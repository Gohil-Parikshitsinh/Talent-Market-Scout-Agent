# PROGRESS.md

Live log of the unattended overnight run. Updated after every phase.

## Status: DONE — started and completed 2026-12-12 (see "FINAL SUMMARY" below for the full report)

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

### Phase 7 — Docs (docs-writer) — ✅ DONE for docs portion (mock samples already done by qa-tester)
Files: `README.md` (full rewrite), `WRITEUP.md` (new, 1-page design writeup), `.env.example`
(added a documented, commented-out `SCOUT_MODE` line; the rest was already correct, left untouched).

Verified myself:
- `pytest -q` still green (67 passed) after doc changes (docs-writer touched no `src/` files).
- Spot-checked README's claims against the actual code: router names (`route_clarity`,
  `route_tool_calls`, `route_volume`) match `graph.py` exactly; the node table's "LLM or code"
  column matches what each node file actually does; the embedded Mermaid diagram is the real
  `docs/graph.mmd` content, not hand-drawn; the "Example output" snippet is the real content of
  `samples/_mock/clear_data_analyst_bangalore/brief.md`, verified byte-for-byte.
- WRITEUP.md's Failure modes section is honest and specific (keyword-based relevance filter,
  salary-period magnitude heuristic, the D17 mock-filler bug, in-process-only persistence,
  un-click-tested Streamlit UI, mock-only verification throughout) — no invented limitations, all
  traceable to real code or DECISIONS.md entries.
- Both docs state plainly, in multiple places, that no real Gemini/Adzuna call has ever been made
  against this codebase, and that the real-key sample runs / Streamlit Cloud deployment / a real
  fresh-clone test are left for the human owner — nothing is overstated as done.

---

## FINAL SUMMARY — overnight run complete

### What's done, by phase (all committed and pushed to `claude/trusting-cori-rcedfe`)

| Phase | Status | Tests |
|---|---|---|
| 0 — Setup, mock infra | ✅ done (check_keys.py intentionally not run) | — |
| 1 — State, skeleton, HITL | ✅ done | (covered by later suites) |
| 2 — Search/tool loop/retry | ✅ done | covered by test_api_errors.py, test_very_few_postings.py, test_routers.py |
| 3 — Analysis (stats + skills) | ✅ done | test_normalise.py, test_stats.py |
| 4 — Brief | ✅ done | test_malformed_llm_output.py, test_salary_edge_cases.py |
| 5 — Robustness/tests | ✅ done | 67 tests total, all passing (`pytest -q`, bare and `-m`) |
| 6 — Streamlit/prefs/diagram | ✅ done (Streamlit Cloud deploy skipped as instructed) | — |
| 7 — Docs + mock samples | ✅ done for mock portion; real-key samples deferred | — |

**67/67 tests passing.** Full pipeline (intake → clarify → plan → fetch/broaden → stats → skills
→ brief → render) works end-to-end in `SCOUT_MODE=mock`, verified directly by me for both the
clear case ("Data Analyst, Bangalore") and the thin/niche case ("Welding Inspector, Loveland" /
"Engineer, Texas"), through the real compiled LangGraph, the real CLI, and (logic-verified) the
real Streamlit app.

Two small bugs were found (by qa-tester and by the Phase 6 subagent) and fixed directly by me as
main agent, both recorded in DECISIONS.md (D17, D21) — neither was ever a user-visible crash.

### What's blocked / deferred (all intentional, not failures)

1. **No real Gemini/Adzuna call has ever been made.** Per CLAUDE.md §11 and the overnight-run
   instructions, everything was built and verified in `SCOUT_MODE=mock`. `scripts/check_keys.py`
   was never run; no `.env` was ever created.
2. **No `docs/graph.png`.** This environment's network doesn't reach `mermaid.ink` and no local
   Graphviz/mermaid-cli is installed. `docs/graph.mmd` (the real Mermaid text) exists and is
   embedded directly in README.md, which GitHub renders natively.
3. **Streamlit UI (`app.py`) was never click-tested in a real browser** — no browser available in
   this environment. Verified: it parses, starts and serves HTTP 200 headless, and its
   invoke/interrupt/resume branching logic was unit-verified directly outside Streamlit.
4. **Streamlit Community Cloud deployment was skipped**, as explicitly instructed.
5. **The optional `approve_plan` interrupt was skipped** (explicitly optional in CLAUDE.md §6 Phase 2).
6. **`samples/clear_data_analyst_bangalore/` and `samples/ambiguous_engineer_texas/` (real-API
   versions) don't exist** — only `samples/_mock/...` equivalents, produced by real `cli.py` runs
   in mock mode. CLAUDE.md's Phase 7 originally planned real-key versions of these.
7. **Fresh-clone-with-real-keys test was not done** — needs real keys. A no-secrets grep check was
   done on `samples/_mock/` instead (clean — no API key patterns found, as expected since mock mode
   never reads `.env`).

### Exact steps for the human owner, with real keys

```bash
cd Talent-Market-Scout-Agent
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set GOOGLE_API_KEY (https://aistudio.google.com/app/apikey),
#            ADZUNA_APP_ID + ADZUNA_APP_KEY (https://developer.adzuna.com/),
#            ADZUNA_COUNTRY (e.g. "in"), and uncomment/set SCOUT_MODE=live
python scripts/check_keys.py                      # should print OK for both Gemini and Adzuna
```

Then, to produce the two real Phase 7 samples CLAUDE.md originally planned:
```bash
python cli.py "Data Analyst, Bangalore"            # should not pause; save output as
                                                    # samples/clear_data_analyst_bangalore/
python cli.py "Engineer, Texas"                    # should pause twice for clarification; save
                                                    # output + a questions.md as
                                                    # samples/ambiguous_engineer_texas/
```
Also worth doing once real keys exist: a genuine fresh-clone test (clone to a new directory,
install, `check_keys.py`, one real run) and — if desired — a real `docs/graph.png` via
`python scripts/export_graph.py` (needs network access to `mermaid.ink`, or a local
Graphviz/mermaid-cli install) and a Streamlit Community Cloud deployment.

### How to run (mock mode — works right now, no keys needed)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python cli.py "Data Analyst, Bangalore"            # clear case, no pause
python cli.py "Engineer, Texas"                    # pauses for clarification

streamlit run app.py                               # web UI

pytest -q                                          # 67 tests, <1s, no network
```

### Top 10 things to understand before the interview

1. **Graph flow**: `START → intake → assess_clarity → {clarify (interrupt) ⟲, apply_clarify_default} →
   plan_search → agent ⇄ tools (ToolNode, search_jobs) → collect_and_dedupe → {broaden_plan ⟲,
   compute_stats} → fan_out → analyse_batch ×N (Send) → merge_analysis → write_brief → render →
   END`. Three loops: clarify, agent↔tools, broaden. See `docs/graph.mmd` / README's embedded diagram.
2. **State fields** (`src/scout/state.py`, frozen after Phase 1): one `AgentState` TypedDict —
   `raw_input, request, clarity, qa_log, clarify_rounds, plan, messages, postings, fetch_attempts,
   api_errors, stats, batch_results, skills, assumptions, brief`. Know what each is for and why it's
   typed the way it is (e.g. `messages`/`batch_results` use reducers — `add_messages`/`operator.add`
   — because they accumulate rather than overwrite).
3. **Interrupt/resume mechanics**: `clarify()` calls `interrupt({"questions": [...]})`, which
   suspends the graph and surfaces `__interrupt__` in the result. The graph is compiled with
   `MemorySaver`, keyed by `thread_id`. The caller resumes with
   `graph.invoke(Command(resume=answers), {"configurable": {"thread_id": thread_id}})` on the
   *same* thread — LangGraph replays checkpointed state up to the interrupt point. Caps at
   `MAX_CLARIFY_ROUNDS` (2), then `apply_clarify_default` takes over.
4. **Routing decisions** (all in `graph.py`): `route_clarity` (clear → plan_search; unclear &
   under cap → clarify; unclear & at cap → apply_clarify_default), `route_tool_calls` (last
   AIMessage has tool_calls → tools; else → collect_and_dedupe), `route_volume` (enough postings →
   compute_stats; too few & attempts left → broaden_plan; too few & attempts exhausted →
   compute_stats anyway, with a logged reason).
5. **Salary normalisation** (`normalise.py::annualise_salary`): disclosed only if
   `salary_is_predicted` is false/0 and min-or-max exists; point = midpoint; period by magnitude
   (< 500 → hourly ×2080; 500–20,000 *non-INR* → monthly ×12 — INR is carved out because Indian
   salaries are usually quoted as annual lakhs; else → already annual); IQR-outlier drop; stats
   only reported once `salary_n ≥ SALARY_MIN_DISCLOSURES` (5), else fields are None but `salary_n`/
   `salary_disclosed_pct` are still always reported (D10) as the evidence for *why* it's withheld.
6. **Confidence rules** (`schemas.confidence_for`, `config.py` thresholds): n≥30 High, 10-29
   Medium, <10 Low — computed once in Python and **overwritten onto every insight after LLM
   generation**, so the model's own confidence claim never survives into the brief.
7. **Send-based batching** (`nodes/analyse.py`): `fan_out` dispatches one `Send("analyse_batch",
   ...)` per `BATCH_SIZE`-sized (40) chunk of postings — always, not only above 200 — so prompts
   stay small regardless of volume; `operator.add` on `batch_results` merges the parallel results;
   `merge_analysis` alias-merges skill names and counts each skill once per posting (a `set` per
   posting, not per mention).
8. **Failure handling, everywhere**: nodes never raise on external failure — Adzuna errors go to
   `api_errors`, defaults/broadens go to `assumptions`, a failed/malformed LLM structured call
   falls back to a heuristic or (for the brief specifically) a deterministic template — all
   recorded, never silent, never a crash. This is CLAUDE.md §7's explicit rule.
9. **The outlook rubric** (`prompts.OUTLOOK_RUBRIC` + `nodes/brief._template_outlook`, D12):
   Favourable needs n_relevant≥30 AND pct_last_7d≥15 AND top-5 employer share<50%; Hard to fill
   is n_relevant<10 OR top-5 share≥70% OR salary_disclosed_pct<10%; else Competitive. Same rubric
   hand-duplicated in both the LLM prompt and the no-LLM fallback — know why that duplication
   exists (no shared source of truth between prompt text and code).
10. **The mock-mode architecture that made this whole overnight build possible**: `SCOUT_MODE`
    (default `"mock"`) switches `llm.py`'s `get_llm()` between a real `ChatGoogleGenerativeAI` and
    a deterministic `MockChatModel` that generically fills any Pydantic schema passed to
    `structured(...)` (with hand-written, realistic fillers for the project's own schemas via
    `_SPECIAL_FILLERS`), and switches `tools.py`'s Adzuna client between real HTTP calls and
    fixture-file loading keyed by `what`/`where` (with failure sentinels `__429__`/`__timeout__`/
    `__500__`/`__empty__`). This is why 67 tests and every phase's own verification run in well
    under a second with zero network access and zero API keys.

Status: **DONE** — all 7 phases complete to the scope this overnight run was authorized for.
Only real-API-key-dependent steps remain, listed above.

## Blocked
Nothing currently blocked. (Earlier in the run, `git push` was refused until the human owner
installed the Claude GitHub App on this repo — resolved after Phase 1; every phase from Phase 0
through Phase 7 is committed and pushed to `claude/trusting-cori-rcedfe`.)
