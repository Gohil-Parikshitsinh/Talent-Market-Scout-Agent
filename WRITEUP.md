# Talent Market Scout Agent — Write-up

## Architecture

The graph (`src/scout/graph.py`) is a straight-line pipeline with three loops: clarify,
agent↔tools search, and broaden-on-thin-market. State (`src/scout/state.py`) is one typed
`AgentState` TypedDict, frozen after Phase 1 so every later node reads/writes an agreed
contract rather than inventing fields as it goes.

The pipeline is split so each stage has exactly one responsibility: `intake`/`assess_clarity`/
`clarify` resolve *what* is being hired for; `plan_search`/`agent`/`tools`/`collect_and_dedupe`/
`broaden_plan` get *evidence* (real postings); `compute_stats`/`analyse_batch`/`merge_analysis`
turn that evidence into *numbers*, with zero LLM involvement; `write_brief` is the only node
that turns numbers into prose, and even then every number it writes is validated against the
evidence afterward. This split is the project's one non-negotiable rule, recorded throughout
as "the LLM reads, Python counts": salary math, percentiles, counts, recency, and confidence
levels are pure Python (`normalise.py`, `nodes/stats.py`, `schemas.confidence_for`), and a
real/mock LLM's own guess at any of those is explicitly overwritten after generation
(`nodes/brief.py::_overwrite_insight_evidence`). The reasoning: a market brief used to justify
a hiring decision has to be auditable — every figure in it should trace back to a posting, not
to a model's confidence.

Skill extraction batches at a fixed `BATCH_SIZE` (40) via LangGraph's `Send` map-reduce
(`fan_out` → `analyse_batch` ×N → `merge_analysis`) unconditionally, not only above 200
postings, because it costs nothing when there are few postings and avoids a second code path
to maintain for the "large volume" case.

## Human-in-the-loop

The pause happens in exactly one place: `clarify()` (`src/scout/nodes/clarify.py`), called
when `route_clarity` (`graph.py`) decides the request is still ambiguous and the clarify-round
cap (`MAX_CLARIFY_ROUNDS`=2) hasn't been hit. It calls `interrupt({"questions": [...]})`, which
suspends the entire graph run and returns control to the caller with `__interrupt__` in the
result.

The graph is compiled with a `MemorySaver` checkpointer (`build_graph()`), keyed by
`thread_id`. The caller — `cli.py`'s `run()` loop, or `app.py`'s form-submit handler — reads
the questions, collects answers, and resumes with
`graph.invoke(Command(resume=answers), {"configurable": {"thread_id": thread_id}})` on the
*same* `thread_id`. LangGraph replays the checkpointed state up to the interrupt and lets
`clarify()`'s `interrupt(...)` call return the resumed value, which `clarify()` merges back
into `request` (keyword-routed per question, `nodes/clarify.py::_route_question`) before
looping back into `assess_clarity`. This can repeat once more (round cap 2) before
`apply_clarify_default` takes over and the run proceeds anyway, with the reason logged to
`assumptions` so the brief says so rather than silently guessing.

Because `MemorySaver` is in-process memory, this only works within one running Python
process — not across a restart (see Failure modes).

## Failure modes

- **Relevance filter is keyword-based, not semantic** (`nodes/fetch.py::is_relevant`): a
  posting is kept if its title shares any meaningful token with the role or a searched title
  variant. This can both miss a genuinely relevant posting with unusual title wording and keep
  an off-topic one that happens to share a common word — it's a deliberate cheap first pass,
  not a guarantee.
- **Salary period classification is a magnitude heuristic**
  (`normalise.py::annualise_salary`): values are bucketed into hourly/monthly/annual purely by
  size, using fixed cutoffs (500, 20,000, with an INR carve-out for the monthly band). A real
  salary that happens to sit right at one of those cutoffs can be misclassified — there's no
  ground truth per-posting period field to check against.
- **The mock LLM's generic structured-output filler is schema-agnostic and not meaningful for
  every model.** `llm.py::_fill_structured` only has hand-written, realistic fillers
  (`_SPECIAL_FILLERS`) for `HiringRequest`, `ClarityCheck`, `SearchPlan`, `SkillBatch`, and
  `MarketBrief`; any other Pydantic model (if a future change introduced one without adding a
  filler) would get content-free defaults (empty strings, zeros, first Literal option) that
  satisfy the schema but mean nothing — fine for keeping the mock from crashing, not fine for
  testing real behaviour of that path.
- **A near-identical bug already surfaced once**: `_fill_market_brief` under-filled `insights`
  with an `if` instead of a `while` when skills was empty, producing only 3 of the required
  minimum 4 insights and raising a Pydantic `ValidationError` inside the mock. It never
  crashed a run (`write_brief`'s own try/except caught it and fell back to the deterministic
  template, exactly as designed), but it shows the generic-filler path is a real source of
  noisy, easy-to-miss edge cases, not just a theoretical risk.
- **The agent↔tools loop's `MAX_TOOL_CALLS` guard resets on every broaden pass** (message
  history is cleared each time), so the true worst-case tool-call ceiling for a full run is
  `(MAX_FETCH_RETRIES + 1) * MAX_TOOL_CALLS` (≤24), not a single global cap of 8 — a deliberate
  reading of the spec, but one a stricter interpretation might disagree with.
- **Both `MemorySaver` and the preferences `InMemoryStore` are purely in-process.** A
  restarted process loses every paused run and every remembered country/currency preference —
  there is no database or file-backed persistence anywhere in this project.
- **The Streamlit UI has never been exercised by an actual human clicking through a browser**
  in this environment (none was available); it was verified by parsing, by a headless
  `streamlit run` HTTP-200 check, and by directly unit-testing its invoke/interrupt/resume
  branching logic in isolation — real interactive use could still surface something those
  checks don't.
- **Everything in this repository — all 67 tests, both committed samples, every phase's own
  verification — has only ever been exercised in `SCOUT_MODE=mock`.** No real Gemini or Adzuna
  call has been made against this codebase yet; real-world behaviour (true free-tier rate
  limiting, Adzuna's actual response shapes/edge cases, a real model's actual clarity
  judgements and skill extraction quality) is unverified.

## What's next

- Run the two required sample requests with real keys (`SCOUT_MODE=live`) and decide whether
  to keep, replace, or supplement the current `samples/_mock/` output with real-API output.
- Get a real `docs/graph.png` — either from an environment with network access to
  mermaid.ink, or a local Graphviz/mermaid-cli install, via the already-written
  `scripts/export_graph.py`.
- Deploy to Streamlit Community Cloud (skipped this round) and do an actual fresh-clone test
  with real keys, end to end — the no-secrets check so far only grepped the mock samples.
- Add the optional `approve_plan` interrupt (a second, pre-search HITL pause to review/edit the
  `SearchPlan` before any Adzuna calls are made) — scoped out as optional in Phase 2.
- Swap the in-memory checkpointer/store for a persistent backend (e.g. a SQLite/Postgres
  checkpointer, a real key-value store for prefs) so a paused run or a learned preference
  survives a process restart — currently both vanish the moment the process stops.
- Click through the Streamlit UI in a real browser and fix whatever that surfaces; the current
  verification is logic-only.
- Tighten the relevance filter past pure keyword overlap (e.g. a lightweight LLM check only
  when token overlap is ambiguous, as the original spec allowed) to reduce both false keeps
  and false drops.
