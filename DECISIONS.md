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

(Further decisions appended below as phases proceed.)
