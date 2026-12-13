"""MarketBrief -> Markdown, and the `brief.json`/`brief.md` save helper.

Kept deliberately dumb: this module only formats a `MarketBrief` that has
already been fully validated/computed (`nodes/brief.py`) — no numbers are
computed or re-derived here, only printed.
"""

from __future__ import annotations

from pathlib import Path

from .schemas import MarketBrief

_OUTLOOK_BADGES = {
    "Favourable": "\U0001F7E2 Favourable",     # green circle
    "Competitive": "\U0001F7E1 Competitive",   # yellow circle
    "Hard to fill": "\U0001F534 Hard to fill",  # red circle
}


def _escape_cell(text: str) -> str:
    """Markdown table cells break on literal `|` and newlines; neither should
    appear in LLM/template prose, but escaping defensively costs nothing."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def render_brief(brief: MarketBrief) -> str:
    """Render a `MarketBrief` as clean, human-readable Markdown."""
    lines: list[str] = []

    lines.append(f"# Talent Market Brief: {brief.role} — {brief.location}")
    lines.append("")
    lines.append(f"*Generated {brief.generated_at}*")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(brief.summary)
    lines.append("")

    lines.append("## Insights")
    lines.append("")
    lines.append("| Dimension | Insight | Confidence | n |")
    lines.append("|---|---|---|---|")
    for insight in brief.insights:
        lines.append(
            f"| {insight.dimension} | {_escape_cell(insight.text)} | {insight.confidence} | {insight.n_postings} |"
        )
    lines.append("")

    lines.append("## Recommendations")
    lines.append("")
    lines.append(f"- **Job title:** {brief.recommendations.job_title}")
    lines.append(f"- **Salary band:** {brief.recommendations.salary_band}")
    if brief.recommendations.top_skills:
        lines.append(f"- **Top skills:** {', '.join(brief.recommendations.top_skills)}")
    lines.append("")

    lines.append("## Hiring Outlook")
    lines.append("")
    badge = _OUTLOOK_BADGES.get(brief.outlook.level, brief.outlook.level)
    lines.append(f"**{badge}**")
    lines.append("")
    lines.append(brief.outlook.reason)
    lines.append("")

    lines.append("## Run Notes")
    lines.append("")
    lines.append(f"- **Postings analysed:** {brief.run_notes.postings_analysed}")
    lines.append(f"- **Fetch attempts (broaden cycles):** {brief.run_notes.fetch_attempts}")
    if brief.run_notes.questions_asked:
        lines.append("- **Questions asked:**")
        for qa in brief.run_notes.questions_asked:
            lines.append(f"  - {qa.question} → {qa.answer}")
    else:
        lines.append("- **Questions asked:** none (request was clear)")
    if brief.run_notes.assumptions:
        lines.append("- **Assumptions:**")
        for a in brief.run_notes.assumptions:
            lines.append(f"  - {a}")
    if brief.run_notes.errors:
        lines.append("- **Errors encountered:**")
        for e in brief.run_notes.errors:
            lines.append(f"  - {e}")
    lines.append("")

    return "\n".join(lines)


def save_brief(brief: MarketBrief, out_dir: Path) -> None:
    """Write `brief.json` (model_dump_json, the authoritative structured
    output) and `brief.md` (its Markdown rendering) into `out_dir`, creating
    it if needed."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "brief.md").write_text(render_brief(brief), encoding="utf-8")
