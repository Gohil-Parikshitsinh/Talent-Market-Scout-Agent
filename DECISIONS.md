# DECISIONS.md

Autonomous decisions made while working unattended overnight, per CLAUDE.md's instruction
to never ask questions and instead record the choice made and why.

---

## D1 — Mock-mode scope for this overnight run

**Decision:** Build and validate everything in `SCOUT_MODE=mock`. Never call real Gemini
or Adzuna APIs, never create a real `.env`, never run `scripts/check_keys.py`.

**Options considered:**
- Attempt live calls with placeholder keys → would fail loudly or silently waste quota,
  and CLAUDE.md §11 explicitly forbids this during development.
- Mock-only (chosen) → matches CLAUDE.md §11 exactly; the human owner runs the two real
  sample requests themselves in Phase 7 once they have keys.

**Why:** CLAUDE.md §11 is explicit and the task instructions reinforce it. No ambiguity.

---

---

## D2 — `state.py` fields for not-yet-built schemas typed as `Any`

**Decision:** `stats`, `skills`, `batch_results`, `brief` reference Pydantic models owned by
analysis-engineer (Phase 3) / brief-writer (Phase 4), which don't exist yet in Phase 1. Typed
loosely as `Any` with a comment naming the real owner and model; those owners tighten the
annotation when they add the model, as an anticipated, pre-approved exception to the
"state.py frozen after Phase 1" rule (CLAUDE.md §5.6) — not a violation of it.

**Why:** Guessing the shape of `MarketStats`/`SkillBatch`/`SkillCount`/`MarketBrief` now risks
locking in a wrong contract; narrowing `Any` → a concrete type later is a strictly additive,
low-risk change each owning subagent can make to their own downstream fields.

## D3 — Mock LLM structured-output + tool-calling contract (`src/scout/llm.py`)

**Decision:** `get_llm()` returns a real `ChatGoogleGenerativeAI` only when `SCOUT_MODE=="live"`.
In mock mode (default), it returns `MockChatModel`, which:
- Answers `with_structured_output(SomeModel)` generically by introspecting the model's fields and
  filling type-appropriate defaults (empty string/0/False/[]/None/first-Literal-option), with a
  small `_SPECIAL_FILLERS` table giving more realistic values for Phase-1 models
  (`HiringRequest`, `ClarityCheck`, `SearchPlan`). It never raises for an unrecognised schema.
- Answers `bind_tools([...])` by popping scripted tool-call batches off a module-level FIFO
  (`TOOL_SCRIPT`), returning an `AIMessage` with those `tool_calls`; an empty queue signals
  "stop calling tools" with `tool_calls=[]`.

**Why:** CLAUDE.md §11 requires a deterministic mock LLM usable by every later phase's structured
and tool-calling nodes, without each phase needing to hand-roll its own fake. A generic
introspecting filler means Phase 3/4's new Pydantic models (`SkillBatch`, `MarketBrief`, …) work
against the mock immediately with content-free-but-valid output; those owners can add their own
`_SPECIAL_FILLERS` entry for meaningful mock content in their own unit tests, or monkeypatch
`get_llm`/`structured` directly — their choice.

## D4 — Clarify answer routing is keyword-based, not a second LLM call

**Decision:** `nodes/clarify.py` routes a resumed answer to a `HiringRequest` field by matching
keywords in the *question text* (e.g. "countr" → country, "role"/"title" → role), rather than
asking the LLM to re-parse. Answers matching a short vague-answer list ("not sure", "n/a", "any",
…) are not applied, so a vague answer correctly fails to resolve ambiguity.

**Why:** `assess_clarity`'s questions come from a small, fixed, targeted template, so keyword
routing is reliable and avoids a second LLM round-trip per clarify round. This also makes the
"two vague rounds → apply default" behavior deterministic and easy to unit test.

## D5 — `MemorySaver` checkpoint serialisation allow-list

**Decision:** Compiled the graph with `JsonPlusSerializer(allowed_msgpack_modules=[HiringRequest,
ClarityCheck, QA, SearchPlan, Posting])` to silence/avoid langgraph's "deserializing unregistered
type" warning (and future hard failure) for our own Pydantic models stored in checkpoints.

**Why:** `MemorySaver` is in-process only for this project (no cross-process checkpoint reload),
so allow-listing our own model classes is safe. Phase 3/4 must add `MarketStats`, `SkillBatch`,
`SkillCount`, `MarketBrief` to this same list when they add those models to `AgentState`.

## D6 — GitHub push is blocked for this session; work continues, committed locally

**Decision:** `git push` to `origin/claude/trusting-cori-rcedfe` fails with `repo_not_connected` —
Claude's GitHub App/connection isn't installed/linked for this repo at the organization level.
This is an account-level fix only the human owner can make (see PROGRESS.md "Blocked" section for
the exact links). Decision: keep working and committing locally every phase regardless, and retry
`git push` periodically; do not stop the run over this, since CLAUDE.md rule 5 says to log a
blocker and move on rather than halt everything.

## D7 — Phase 2: posting cache keyed by `thread_id`, not a new state field

**Decision:** `tools.py` caches full fetched `Posting` lists per run under the graph's existing
`configurable.thread_id` (read via a reserved `config: RunnableConfig` tool parameter that
LangChain auto-injects and excludes from the model-visible tool schema), instead of adding a new
`run_id` field to the frozen `AgentState`.

**Why:** `thread_id` is already unique per CLI/Streamlit run and already threaded through every
node automatically — reusing it keeps `state.py` untouched. Noted as a version-sensitive
mechanism (verified against the installed langchain_core 1.9.4/langgraph 1.3.3); flagged in
`tools.py`'s docstring in case a future library upgrade changes that injection behavior.

## D8 — Phase 2: `fetch_attempts` increments on every collection pass, including the first

**Decision:** `collect_and_dedupe` increments `fetch_attempts` every time it runs, not only on
broaden passes. `route_volume` compares `fetch_attempts <= MAX_FETCH_RETRIES`, so the net effect
is exactly `MAX_FETCH_RETRIES` (2) broaden passes before giving up — verified empirically with the
niche-role fixture (broadens exactly twice, then continues with 3 postings and a note).

## D9 — Phase 2: `MAX_TOOL_CALLS` bounds each search pass, not the whole run

**Decision:** The agent⇄tools loop is bounded by `MAX_TOOL_CALLS` per pass; `broaden_plan` clears
message history between passes (so the budget naturally resets), making a full run's tool-call
ceiling `(MAX_FETCH_RETRIES + 1) * MAX_TOOL_CALLS` (≤ 24), not a single global cap of 8.

**Why:** CLAUDE.md's "MAX_TOOL_CALLS guard" reads most naturally as bounding one fetch/search
cycle (prevents one agent loop from spinning forever on one plan), while the separate, explicit
`MAX_FETCH_RETRIES` cap already bounds how many times the whole cycle can repeat. Documented as an
explicit, revisitable judgment call in `nodes/fetch.py`'s module docstring rather than left as a
silent gap.

## D10 — Phase 3: `salary_n`/`salary_disclosed_pct` always populated, even below threshold

**Decision:** When `salary_n < SALARY_MIN_DISCLOSURES` (5), `compute_stats` nulls out
`salary_median`/`salary_p25`/`salary_p75`/`currency`, but keeps `salary_n` and
`salary_disclosed_pct` as real numbers (not None).

**Why:** Those two fields are the *evidence* for why pay couldn't be summarised — the brief needs
to be able to say "only 3 of 40 postings disclosed pay" rather than just silently omitting salary.
CLAUDE.md's "set salary fields to None" is read as the derived-statistic fields, not the raw counts.

## D11 — Phase 3: `fan_out` dispatches one empty batch on zero postings, never `[]`

**Decision:** When there are zero postings, `fan_out` still issues exactly one `Send` with an
empty batch, rather than returning `[]`.

**Why:** A LangGraph conditional edge returning `[]` has no mechanism to "skip forward" — it would
silently dead-end that branch before `merge_analysis`/`write_brief`/`render` ever ran. One
empty-batch dispatch keeps the graph always reaching the end, which matters for the "very few
postings" and "API down" edge cases CLAUDE.md requires handling gracefully.

## D12 — Phase 4: outlook rubric (encoded identically for the LLM prompt and the no-LLM fallback)

**Decision:** Hiring outlook is: **Favourable** when `n_relevant≥30` AND `pct_last_7d≥15` AND
top-5 employer share `<50%`; **Hard to fill** when `n_relevant<10` OR top-5 share `≥70%` OR
`salary_disclosed_pct<10%`; else **Competitive**. The same rubric is written out in
`prompts.OUTLOOK_RUBRIC` (for the live LLM) and reimplemented as a Python `if`-chain in
`nodes/brief._template_outlook` (for the no-LLM template fallback) — kept in sync by hand since a
prompt-text rubric and a code rubric can't share one source of truth.

**Why:** A market is easy to hire into when postings are plentiful, active, and not concentrated
in a few employers; it's hard when postings are scarce, dominated by very few employers (a niche
market), or so opaque on pay that something unusual is likely going on. Simple, explainable,
defensible in an interview.

## D13 — Phase 4: number-validation only scans `insight.text`, with a small structural-label allowlist

**Decision:** The "every number traces to evidence" check scans only each `Insight.text` (not
`summary`/`recommendations`/`outlook.reason`), matching the agent spec's literal wording. A small
fixed allowlist of structural-label numbers (7, 25, 30, 50, 75, 100 — things like "last 7 days" or
"P75") is excluded from the check so standard phrasing doesn't false-positive as an invented
number. On failure: retry once with the validation error appended to the prompt; still-failing →
deterministic template brief, built straight from `MarketStats`/`SkillCount`, no LLM, never crashes.

## D14 — Phase 4: `state.py` circular import between `schemas.py` and `state.py`

**Decision:** `state.py`'s `brief` field is `Optional["MarketBrief"]` (string forward-ref), with a
runtime import of `schemas.MarketBrief` placed at the bottom of `state.py`, since `schemas.py`
needs to import `QA` from `state.py`. Verified `StateGraph(AgentState)` still compiles correctly
with this resolution order.

## D15 — Known test-runner quirk: use `python -m pytest`, not bare `pytest`

**Noted (not yet fixed):** bare `pytest` fails because the repo root isn't automatically on
`sys.path`, so `tests/conftest.py`'s `from src.scout import config` fails to import. `python -m
pytest` (which puts cwd on `sys.path`) works fine and is what every phase has verified with so far.
Left for qa-tester (Phase 5) to decide whether a `pyproject.toml`/`pytest.ini` `pythonpath` setting
is worth adding, since it's a one-line convenience fix, not a correctness bug.

## D16 — Phase 5: added `pytest.ini` so bare `pytest` matches CLAUDE.md §8's documented command

**Decision:** Added `pythonpath = .` to a new `pytest.ini`, fixing bare `pytest -q` (previously only
`python -m pytest -q` worked, since the repo root wasn't on `sys.path`). CLAUDE.md §8 documents
`pytest -q` as the command, so the documented command was made to work rather than leaving the
quirk for the README to explain around.

## D17 — Bug found by qa-tester, fixed by main agent: mock `MarketBrief` filler under-filled insights

**Bug:** `src/scout/llm.py::_fill_market_brief` used `if len(insights) < 4: insights.append(...)`
to pad up to the schema's `min_length=4` on `insights`. With zero skills (reachable whenever
`n_relevant == 0`, e.g. a search that returns nothing), only 3 insights were ever built (2 base +
1 from the `if`), so `MarketBrief(...)` raised a Pydantic `ValidationError` inside the mock. This
was never visible as a crash — `nodes/brief.py`'s own `try/except` catches it and falls back to the
deterministic template brief, exactly as CLAUDE.md §7 requires — but it logged a noisy, confusing
traceback for what should be a benign, fully-expected mock-filler condition.

**Fix:** Changed `if` to `while` (mirroring the real fallback template in `nodes/brief.py`, which
already used `while`), verified directly: the zero-postings case now produces exactly 4 insights
and no exception. Fixed by the main agent directly (one-line, clearly diagnosed by qa-tester with
exact file/line) rather than re-delegating back to graph-architect for a trivial change.

## D18 — Phase 6: `build_graph(store=None)` keeps every existing caller unchanged

**Decision:** `graph.py::build_graph` gained an optional `store: Optional[BaseStore] = None`
parameter, defaulting to a fresh `InMemoryStore()` per call when omitted — so `cli.py` and all 67
existing tests, which call `build_graph()` with no arguments, behave exactly as before. `app.py`
passes its own process-wide cached store explicitly so prefs persist across requests in the same
Streamlit session/process.

**Why:** Adding a required new argument to a function already used everywhere would be a
needless breaking change for a Phase-6 "extra"; defaulting it keeps Phases 1-5 untouched.

## D19 — Phase 6: country/currency prefs keyed by `user_id`, applied only when unspecified

**Decision:** `nodes/intake.py` reads/writes a pref under namespace `("scout_prefs",)`, key =
`configurable.user_id` (falling back to the literal `"default"` for any caller that doesn't set
one, e.g. `cli.py`/tests). It fills `country`/`currency` from the stored pref only when the
current request's parse didn't already produce one — never overrides an explicit value — then
always re-saves whatever the request ended up with.

**Why:** This directly matches CLAUDE.md's "InMemoryStore for currency/country prefs" scope
without inventing a bigger preferences system; it also means a remembered country can resolve an
otherwise location-ambiguous request without an extra clarify round, which was verified directly
(two requests, same `user_id`/store, different `thread_id`: the second picked up the first's
country and skipped the interrupt it would otherwise have needed).

## D20 — Phase 6: graph diagram ships as Mermaid text only, not PNG

**Decision:** `scripts/export_graph.py` always writes `docs/graph.mmd` (real Mermaid text from the
compiled graph), then makes exactly one bounded attempt at `draw_mermaid_png()` before falling
back — no retry loop, since this environment's network allowlist doesn't include `mermaid.ink`
(confirmed: proxy returns `403 connect_rejected`) and no local Graphviz/mermaid-cli is installed.

**Why:** Burning time retrying a request this environment will never allow through wastes effort;
the `.mmd` text is still a complete, accurate, real diagram the human owner (or a future session
with network access or a local renderer) can turn into a PNG with the same script, one command.

## D21 — Main agent fix: namespaced Streamlit clarify-answer widget keys by round

**Issue (reported by the Phase 6 subagent as an open caveat, not a bug it needed to fix):** `app.py`'s
clarify-answer `st.text_input` widgets reused keys `clarify_0`, `clarify_1`, ... across every
clarify round; Streamlit keeps a widget's typed value across reruns under the same key, so a
second clarify round's input could start pre-filled with the first round's typed answer even
though the *question* at that index differs between rounds. Cosmetic (the user can always retype),
but confusing in a live demo.

**Fix:** Added `st.session_state.clarify_round` (an int bumped every time new clarify questions
are stored, reset to 0 on a brand-new request) and namespaced the widget keys as
`clarify_{round}_{i}`, so each round gets fresh, non-colliding widgets. Verified `app.py` still
parses and `pytest -q` remains green (67 passed) after the change. Applied directly by the main
agent since it was a small, well-isolated, already-diagnosed fix in a file I was reviewing anyway.

(Further decisions appended below as phases proceed.)
