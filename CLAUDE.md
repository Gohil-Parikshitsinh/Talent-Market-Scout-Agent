# CLAUDE.md — Talent Market Scout Agent

You are the **main agent (orchestrator)** for this repo. You plan, delegate to subagents,
review their work, run checks, and commit. You do not write large modules yourself when a
subagent owns them.

---

## 1. What we are building

A **human-in-the-loop LangGraph agent** that turns a hiring request (e.g. "Data Analyst,
Bangalore") into an evidence-backed **talent market brief**:

- how many jobs are open, how recent, top employers
- what they pay (median, P25–P75, % disclosing pay)
- most-requested skills (counted once per posting, variants merged)
- hiring outlook: Favourable / Competitive / Hard to fill

Output: `brief.json` + `brief.md`. Every number must trace back to real postings.

**Stack:** Python 3.11+, LangGraph, LangChain, Gemini (free tier, via
`langchain-google-genai`), Adzuna Jobs API, Pydantic v2, httpx, tenacity, Streamlit, pytest.

---

## 2. Non-negotiable requirements (from the assessment)

- [ ] `StateGraph` with a **typed state schema** — every field explainable
- [ ] Clarify pause via **`interrupt()`**, resumed with **`Command(resume=...)`**
- [ ] **`MemorySaver`** checkpointer; pause/resume on the same `thread_id`
- [ ] **Conditional edges** for: (a) clarify or skip, (b) enough postings or fetch again
- [ ] Jobs API exposed as a LangChain **`@tool`** and **bound to the model** (`bind_tools`)
- [ ] Brief produced through **Pydantic structured output** — never parsed from free text
- [ ] Broaden + refetch **at most 2 times**, then continue and say so in the brief
- [ ] Batch analysis when postings > 200 (we batch always, ~40 per batch)
- [ ] Graceful handling: >200 postings, very few postings, vague request/answer,
      missing/hourly salary, API 429/timeouts/errors

---

## 3. Architecture

```
START → intake → assess_clarity ──clear──────────────────────┐
                     │ unclear & rounds<2                     │
                     ▼                                        │
                 clarify (interrupt) ──resume──► assess_clarity
                                                              ▼
                                       plan_search → [approve_plan (interrupt, optional)]
                                                              ▼
                                       agent (LLM.bind_tools) ⇄ tools (ToolNode)
                                                              ▼
                                       collect_and_dedupe
                                                              ▼
                                  route_volume ──<30 & attempts<2──► broaden_plan → agent
                                                              │ else
                                                              ▼
                                       compute_stats   (pure Python, no LLM)
                                                              ▼
                                       fan_out ──Send──► analyse_batch ×N (LLM: skills)
                                                              ▼
                                       merge_analysis
                                                              ▼
                                       write_brief (structured output) → render → END
```

### Core design rule
**The LLM reads, Python counts.** Salary math, percentiles, counts, recency, confidence
levels are computed in code. The LLM only: parses intake, judges clarity, plans search,
calls tools, extracts skills, writes prose. The brief prompt may use ONLY numbers from
`MarketStats`.

### State (`src/scout/state.py`)
| Field | Type | Purpose |
|---|---|---|
| `raw_input` | str | original user text |
| `request` | HiringRequest | role, location, seniority, work_mode, currency, country |
| `clarity` | ClarityCheck \| None | is_clear, questions (1–3), reason |
| `qa_log` | list[QA] | questions asked + answers (→ run notes) |
| `clarify_rounds` | int | cap = 2 |
| `plan` | SearchPlan \| None | title_variants, country, where, max_days_old, target_n |
| `messages` | Annotated[list, add_messages] | agent ↔ tool loop |
| `postings` | list[Posting] | deduped, normalised, relevant |
| `fetch_attempts` | int | broaden cap = 2 |
| `api_errors` | list[str] | logged, never raised |
| `stats` | MarketStats \| None | computed in Python |
| `batch_results` | Annotated[list[SkillBatch], operator.add] | Send fan-in |
| `skills` | list[SkillCount] | merged, normalised |
| `assumptions` | list[str] | every default/broaden decision |
| `brief` | MarketBrief \| None | final output |

### Fixed thresholds (keep in `src/scout/config.py`)
- `MIN_POSTINGS = 30`, `MAX_FETCH_RETRIES = 2`, `MAX_CLARIFY_ROUNDS = 2`
- `BATCH_SIZE = 40`, `MAX_TOOL_CALLS = 8`, `RESULTS_PER_PAGE = 50`
- Confidence: n ≥ 30 → High, 10–29 → Medium, < 10 → Low (computed in code, LLM can't override)
- Salary stats only if ≥ 5 postings disclose pay; `salary_is_predicted=1` counts as NOT disclosed
- Salary normalisation: value < 500 → hourly ×2080; 500–20000 (non-INR) → monthly ×12; report annual

---

## 4. Repo layout

```
talent-market-scout/
├── CLAUDE.md
├── .claude/agents/          # subagent definitions
├── src/scout/
│   ├── config.py            # env + thresholds
│   ├── llm.py               # Gemini factory + rate limiter + retry/fallback
│   ├── state.py             # AgentState + input/intermediate Pydantic models
│   ├── schemas.py           # MarketBrief + output models
│   ├── prompts.py           # all prompts in one place
│   ├── tools.py             # Adzuna client + @tool search_jobs
│   ├── normalise.py         # salary + skill alias normalisation, dedupe
│   ├── render.py            # MarketBrief → Markdown
│   ├── graph.py             # StateGraph wiring, routers, compile()
│   └── nodes/
│       ├── intake.py  clarify.py  plan.py  fetch.py
│       ├── stats.py   analyse.py  brief.py
├── app.py                   # Streamlit UI
├── cli.py                   # terminal runner (handles interrupt/resume)
├── scripts/check_keys.py
├── samples/                 # clear + ambiguous runs
├── tests/  (fixtures/postings.json)
├── README.md  WRITEUP.md  .env.example  requirements.txt
```

---

## 5. Subagents and ownership

| Subagent | Owns | Phases |
|---|---|---|
| `graph-architect` | state.py, graph.py, llm.py, nodes/intake, nodes/clarify, nodes/plan, cli.py, app.py | 1, 2 (edges), 6 |
| `tools-engineer` | tools.py, nodes/fetch.py, normalise.py (dedupe) | 2 |
| `analysis-engineer` | nodes/stats.py, nodes/analyse.py, normalise.py (salary + skills) | 3 |
| `brief-writer` | schemas.py, prompts.py, nodes/brief.py, render.py | 4 |
| `qa-tester` | tests/, samples/ | 5, 7 |
| `docs-writer` | README.md, WRITEUP.md, .env.example | 7 |

**Delegation rules**
1. Give each subagent: the phase, exact tasks, files it may touch, and the "done when" check.
2. Subagents stay inside their owned files. Cross-module changes come back to the main agent.
3. Every subagent reports: files changed, how to test, open issues.
4. Main agent runs the "done when" check itself before committing.
5. After Phase 1, Phase 2 (`tools-engineer`) and Phase 3 (`analysis-engineer`) may run in
   parallel — Phase 3 builds against `tests/fixtures/postings.json`.
6. `state.py` is frozen after Phase 1. Schema changes need main-agent approval.

---

## 6. Phase checklist (update as you go)

### Phase 0 — Setup
- [x] requirements.txt, .gitignore (.env), .env.example, folder skeleton
- [ ] `scripts/check_keys.py` → one Gemini call + one Adzuna call print OK — **intentionally not run**
      during this mock-mode build per §11 (no real keys exist in this environment); human owner runs
      this once in Phase 7 with real keys.

### Phase 1 — State + skeleton + HITL  (`graph-architect`)
- [x] Pydantic models + AgentState
- [x] llm.py with InMemoryRateLimiter + retry (live mode) / deterministic mock model (mock mode, default)
- [x] intake, assess_clarity, clarify (interrupt), route_clarity
- [x] stub downstream nodes; compile with MemorySaver; cli.py resume loop
- ✅ "Engineer, Texas" pauses & resumes; "Data Analyst, Bangalore" skips; double-vague → assumption

### Phase 2 — Search + tool loop + retry  (`tools-engineer`)
- [x] Adzuna client with tenacity (429/5xx/timeout), errors returned not raised
- [x] `@tool search_jobs`, compact return, full results cached
- [x] plan_search, agent ⇄ ToolNode with MAX_TOOL_CALLS guard
- [x] collect_and_dedupe (id, then title+company+city), relevance filter
- [x] route_volume + broaden_plan (variants → wider location + 60 days)
- [ ] (optional) approve_plan interrupt — skipped, optional and not needed for the core flow
- ✅ ≥30 postings for clear case; niche role broadens twice and continues; network off ≠ crash
  (all three verified directly by the main agent, mock mode, see PROGRESS.md)

### Phase 3 — Analysis  (`analysis-engineer`)
- [x] fixture of ~250 messy postings
- [x] salary normalisation; compute_stats (no LLM)
- [x] fan_out with Send → analyse_batch → merge_analysis; skill aliases; once-per-posting count
- [x] unit tests
- ✅ 250-posting fixture runs without context/rate errors; tests pass (30 passed)

### Phase 4 — Brief  (`brief-writer`)
- [x] MarketBrief schemas; confidence computed in code
- [x] write_brief via with_structured_output; RunNotes filled from state
- [x] number-validation check → retry once → template fallback
- [x] render.py → brief.md
- ✅ both samples produce JSON + MD; all numbers match stats (verified directly by main agent)

### Phase 5 — Robustness  (`qa-tester`)
- [x] tests for each edge case + each router
- ✅ `pytest` green (67 passed; bare `pytest` and `python -m pytest` both work via `pytest.ini`)

### Phase 6 — Extras
- [x] Streamlit UI with pause handling (`app.py`)
- [x] InMemoryStore for currency/country prefs
- [ ] deploy to Streamlit Community Cloud — **skipped per overnight-run instructions**
- [x] export graph diagram — **`docs/graph.mmd` (Mermaid text) only**: this environment's network
      doesn't allow `mermaid.ink` (the PNG renderer LangGraph calls out to) and no local
      Mermaid/Graphviz renderer is installed; `scripts/export_graph.py` tries the PNG once, falls
      back immediately. Human owner can run it again with network access or a local renderer to
      get `docs/graph.png`.

### Phase 7 — Deliverables  (`qa-tester`, `docs-writer`)
- [x] samples/_mock/clear_data_analyst_bangalore/ (mock mode, not real keys — see note below)
- [x] samples/_mock/ambiguous_engineer_texas/ (+ questions.md)
- [ ] README, WRITEUP.md (1 page)
- [ ] fresh-clone test; no secrets in git history — **deferred**: real per-key fresh-clone test needs
      real keys; a no-secrets grep check was done on samples/_mock/ instead (see PROGRESS.md)

Note: per explicit overnight-run instructions, Phase 7's two required samples were produced in
`SCOUT_MODE=mock` under `samples/_mock/` instead of with real API keys under `samples/`. The human
owner should run the two real sample requests once they have keys (see PROGRESS.md's final section
for exact steps) and decide whether to keep, replace, or supplement the mock samples.

---

## 7. Coding conventions

- Type hints everywhere; Pydantic v2 models; small pure functions.
- Each node: `def node_name(state: AgentState) -> dict` returning only changed keys.
- Routers live in `graph.py` and return string literals that match edge names.
- All prompts in `prompts.py`. All thresholds in `config.py`. No magic numbers in nodes.
- Use `logging`, not `print` (except `cli.py`).
- Never raise out of a node for external failures — record in `api_errors`/`assumptions`.
- Keep LLM inputs small: send postings as compact dicts (id, title, company, snippet).

## 8. Commands

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env              # fill GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY, LLM_MODEL
python scripts/check_keys.py
python cli.py "Data Analyst, Bangalore"
streamlit run app.py
pytest -q
```

## 9. Git rules

- Commit after each phase passes its check: `phase-N: <what works now>`.
- Small meaningful commits inside a phase are fine (`tools: add tenacity retry on 429`).
- **Never commit `.env`, API keys, or the assessment PDF.**
- Repo stays public.

## 10. Don'ts

- Don't use any off-the-shelf salary/labour-market product as the core logic.
- Don't let the LLM invent or compute numbers.
- Don't add features before Phases 1–4 pass — a working core beats unfinished extras.
- Don't write code the human owner can't explain; add short docstrings explaining *why*.

## 11. No-live-API rule (development)

- NEVER call the real Gemini or Adzuna APIs during development or tests. Do not run
  `scripts/check_keys.py`. Do not read or print `.env` values.
- `config.py` has `SCOUT_MODE = os.getenv("SCOUT_MODE", "mock")`. Only `"live"` uses real APIs.
- **Mock Adzuna:** `tests/fixtures/adzuna/*.json` — raw responses in the exact documented
  Adzuna format: top-level `count`, `mean`, `results[]`; each result has `id, title,
  description (truncated ~500 chars), created (ISO 8601, e.g. "2026-12-01T10:00:00Z"),
  redirect_url, salary_min, salary_max, salary_is_predicted, contract_time, contract_type,
  company.display_name, location.display_name, location.area[], category.label`.
  Include: a normal page (50 results), a sparse page (3 results), an empty page,
  INR and USD salaries, hourly values, missing salary, predicted salary
  (as 0/1 AND as true/false — parse both), duplicates across pages, skill spelling variants.
  Cover at least: "data analyst"/Bangalore (in), "software engineer"/Austin (us),
  "civil engineer"/Texas (us), plus one niche role that returns few results.
- `tools.py` in mock mode loads fixtures by matching `what`/`where`; unmatched → sparse fixture.
  Simulate failures with `what="__429__"`, `"__timeout__"`, `"__500__"`.
- **Mock LLM:** `llm.py` in mock mode returns a scripted fake chat model that returns valid
  Pydantic objects for each structured-output call and scripted tool calls for the agent node.
  Keep the mock deterministic so tests are stable.
- **Tests:** an autouse pytest fixture in `tests/conftest.py` blocks all real network
  (monkeypatch httpx) so any leaked live call fails loudly.
- Live mode is used only in Phase 7 for the two real sample runs, done by the human owner.