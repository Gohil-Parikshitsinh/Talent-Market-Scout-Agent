# Clarifying questions asked and answers given

Input: `python cli.py "Engineer, Texas"` (run in `SCOUT_MODE=mock`, the default — no real
Gemini/Adzuna calls were made; see docs/DESIGN.md §11).

The initial request ("Engineer, Texas") was judged unclear for two reasons: "Engineer" spans
many sub-disciplines (Software/Civil/Mechanical/...), and "Texas" is a state, not a specific
city. The country (`us`) was inferable from "Texas" alone, so no third question about country
was needed.

| # | Question | Answer given |
|---|---|---|
| 1 | Which specific Engineer discipline/title do you mean (e.g. Software, Civil, Mechanical)? | Software Engineer |
| 2 | Which specific city in Texas should we focus on? | Austin |

After these answers, `assess_clarity` re-ran against the merged request (`role='Software
Engineer', location='Austin', country='us'`) and judged it clear — the run proceeded straight
to `plan_search` with no second clarify round needed.
