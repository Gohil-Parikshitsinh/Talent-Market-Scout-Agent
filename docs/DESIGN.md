# Design — Talent Market Scout Agent

Design spec and build plan for this repo: requirements, architecture, state, thresholds,
module boundaries, build phases and conventions. Code comments reference sections here
as `docs/DESIGN.md §N`.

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
- `BATCH_SIZE = 100`, `MAX_TOOL_CALLS = 8`, `MAX_AGENT_ROUNDS = 2`, `RESULTS_PER_PAGE = 50`
- Confidence: n ≥ 30 → High, 10–29 → Medium, < 10 → Low (computed in code, LLM can't override)
- Salary stats only if ≥ 5 postings disclose pay; `salary_is_predicted=1` counts as NOT disclosed
- Salary normalisation: value < 500 → hourly ×2080; 500–20000 (non-INR) → monthly ×12; report annual

---

## 4. Repo layout

```
talent-market-scout/
├── docs/DESIGN.md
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

## 5. Module ownership

| Area | Files | Phases |
|---|---|---|
| Graph core | state.py, graph.py, llm.py, nodes/intake, nodes/clarify, nodes/plan, cli.py, app.py | 1, 2 (edges), 6 |
| Search | tools.py, nodes/fetch.py, normalise.py (dedupe) | 2 |
| Analysis | nodes/stats.py, nodes/analyse.py, normalise.py (salary + skills) | 3 |
| Brief | schemas.py, prompts.py, nodes/brief.py, render.py | 4 |
| Tests & samples | tests/, samples/ | 5, 7 |
| Docs | README.md, WRITEUP.md, .env.example | 7 |

**Build rules**
1. Each phase has explicit tasks and a "done when" check; a phase is committed only after its check passes.
2. Modules stay inside their own files; cross-module changes go through the graph core.
3. After Phase 1, Phase 2 (search) and Phase 3 (analysis) can be built in parallel —
   Phase 3 builds against `tests/fixtures/postings.json`.
4. `state.py` is frozen after Phase 1; schema changes are deliberate and reviewed.

---

## 6. Build phases

### Phase 0 — Setup
- [x] requirements.txt, .gitignore (.env), .env.example, folder skeleton
- [ ] `scripts/check_keys.py` → one Gemini call + one Adzuna call print OK — **intentionally not run**
      during this mock-mode build per §11 (no real keys used during development); run manually
      this once in Phase 7 with real keys.

### Phase 1 — State + skeleton + HITL  
- [x] Pydantic models + AgentState
- [x] llm.py with InMemoryRateLimiter + retry (live mode) / deterministic mock model (mock mode, default)
- [x] intake, assess_clarity, clarify (interrupt), route_clarity
- [x] stub downstream nodes; compile with MemorySaver; cli.py resume loop
- ✅ "Engineer, Texas" pauses & resumes; "Data Analyst, Bangalore" skips; double-vague → assumption

### Phase 2 — Search + tool loop + retry  
- [x] Adzuna client with tenacity (429/5xx/timeout), errors returned not raised
- [x] `@tool search_jobs`, compact return, full results cached
- [x] plan_search, agent ⇄ ToolNode with MAX_TOOL_CALLS guard
- [x] collect_and_dedupe (id, then title+company+city), relevance filter
- [x] route_volume + broaden_plan (variants → wider location + 60 days)
- [ ] (optional) approve_plan interrupt — skipped, optional and not needed for the core flow
- ✅ ≥30 postings for clear case; niche role broadens twice and continues; network off ≠ crash
  (all three verified in mock mode)

### Phase 3 — Analysis  
- [x] fixture of ~250 messy postings
- [x] salary normalisation; compute_stats (no LLM)
- [x] fan_out with Send → analyse_batch → merge_analysis; skill aliases; once-per-posting count
- [x] unit tests
- ✅ 250-posting fixture runs without context/rate errors; tests pass (30 passed)

### Phase 4 — Brief  
- [x] MarketBrief schemas; confidence computed in code
- [x] write_brief via with_structured_output; RunNotes filled from state
- [x] number-validation check → retry once → template fallback
- [x] render.py → brief.md
- ✅ both samples produce JSON + MD; all numbers match stats

### Phase 5 — Robustness  
- [x] tests for each edge case + each router
- ✅ `pytest` green (67 passed; bare `pytest` and `python -m pytest` both work via `pytest.ini`)

### Phase 6 — Extras
- [x] Streamlit UI with pause handling (`app.py`)
- [x] InMemoryStore for currency/country prefs
- [ ] deploy to Streamlit Community Cloud
- [x] export graph diagram — `docs/graph.mmd` (Mermaid); `scripts/export_graph.py` also tries a PNG
      when a renderer is reachable

### Phase 7 — Deliverables
- [x] mock samples in `samples/_mock/` (clear + ambiguous, with questions.md)
- [ ] real-key samples in `samples/` (clear + ambiguous)
- [x] README, WRITEUP.md (1 page)
- [ ] fresh-clone test with real keys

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
cp .env.example .env              # fill GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY, LLM_MODELS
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
- Add short docstrings explaining *why*, not just what.

## 11. Mock mode (development)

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
- Live mode is used only in Phase 7 for the two real sample runs, run manually with real keys.