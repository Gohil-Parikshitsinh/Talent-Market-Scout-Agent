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

(Sections below filled in as each phase completes.)

## Blocked
- **GitHub push is refused for this repo**: `git push` fails with `repo_not_connected` —
  Claude's GitHub access is not connected/installed for `gohil-parikshitsinh/talent-market-scout-agent`
  at the organization level. Likely cause: the Claude GitHub App isn't installed on this repo, or the
  GitHub connection needs re-linking. Fix (human owner, when awake): install the Claude GitHub App at
  https://github.com/apps/claude/installations/select_target, or reconnect GitHub at
  https://claude.ai/customize/connectors?auth_start=github&auth_start_force=1 — then any push from a
  new/continued session will go through. In the meantime, every phase is still committed locally on
  `claude/trusting-cori-rcedfe` so no work is lost; I will keep retrying the push periodically and will
  push everything in one go the moment it succeeds.
