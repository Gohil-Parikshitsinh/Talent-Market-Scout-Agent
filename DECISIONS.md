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

(Further decisions appended below as phases proceed.)
