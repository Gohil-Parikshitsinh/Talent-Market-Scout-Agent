"""Streamlit UI for the Talent Market Scout Agent — three-panel workspace
(dark sidebar, cream canvas, orange accent, monospace). Presentation only:
every behaviour this file relies on (pause/resume on `thread_id`, the
agent<->tools search loop, analysis, write_brief) is unchanged — this module
just streams the graph's own node updates into a friendlier progress view
and renders the same `AgentState`/`MarketBrief` data as cards instead of
raw Markdown.

Same mental model as `cli.py`'s resume loop, adapted to Streamlit's
rerun-the-whole-script-on-every-interaction execution model:

- `cli.py` can literally `while "__interrupt__" in result: ...` because it
  owns the process and blocks on `input()`.
- Streamlit can't block mid-script for a browser round-trip, so the "loop"
  is instead spread across reruns: each click/chat submission triggers one
  `graph.stream(...)` call, and whatever the result was (`__interrupt__`
  again, or a finished state) is stashed in `st.session_state` so the *next*
  rerun knows whether to draw the clarifying-questions form again or the
  final brief.

Runs entirely in `SCOUT_MODE=mock` by default (see `src/scout/config.py`) —
nothing here touches `GOOGLE_API_KEY`/`ADZUNA_APP_ID`, so it works with no
`.env` at all.
"""

from __future__ import annotations

import html
import uuid
from typing import Optional

import pandas as pd
import streamlit as st
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.scout import config as scout_config
from src.scout.graph import build_graph
from src.scout.llm import ModelConfigError, QuotaExhaustedError, quota_exhausted_message
from src.scout.render import format_money, render_brief
from src.scout.tools import get_cached_adzuna_stats

st.set_page_config(page_title="Talent Scout", page_icon="\U0001F50D", layout="wide")

# ---------------------------------------------------------------------------
# Theme: cream canvas, dark sidebar, orange accent, monospace - injected CSS
# only (no custom components), so this stays one file and keeps working
# through ordinary Streamlit upgrades even if a specific selector drifts.
# ---------------------------------------------------------------------------

_BG = "#F3EFE4"
_SIDEBAR_BG = "#1E1E1C"
_ACCENT = "#FF6A13"
_INK = "#1E1E1C"

_OUTLOOK_COLOR = {"Favourable": "#1E8E3E", "Competitive": "#E8A400", "Hard to fill": "#B3261E"}
_OUTLOOK_DOT = {"Favourable": "\U0001F7E2", "Competitive": "\U0001F7E1", "Hard to fill": "\U0001F534"}
_CONFIDENCE_COLOR = {"High": "#1E8E3E", "Medium": "#E8A400", "Low": "#B3261E"}

_EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Nurse, London"]

# One label per visible "phase" of the graph - several nodes collapse into
# the same label so the user sees a short, meaningful sequence rather than
# fourteen internal node names (docs/DESIGN.md §3's own phase diagram groups
# them the same way: search loop, analysis, brief).
_NODE_LABELS = {
    "intake": "Understanding request",
    "assess_clarity": "Checking clarity",
    "plan_search": "Planning search",
    "agent": "Searching Adzuna",
    "tools": "Searching Adzuna",
    "collect_and_dedupe": "Searching Adzuna",
    "broaden_plan": "Searching Adzuna",
    "compute_stats": "Analysing postings",
    "analyse_batch": "Analysing postings",
    "merge_analysis": "Analysing postings",
    "write_brief": "Writing brief",
    "render": "Writing brief",
}


def _inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;700&display=swap');

        html, body, [class^="st-"], [class*=" st-"] {{
            font-family: 'JetBrains Mono', monospace !important;
        }}

        #MainMenu, header[data-testid="stHeader"], footer {{ visibility: hidden; height: 0; }}
        [data-testid="stToolbar"] {{ display: none; }}

        .stApp {{ background-color: {_BG}; color: {_INK}; }}

        section[data-testid="stSidebar"] {{ background-color: {_SIDEBAR_BG}; }}
        section[data-testid="stSidebar"] * {{ color: {_BG} !important; }}
        section[data-testid="stSidebar"] button {{
            background-color: #2C2C29 !important;
            border: 1px solid rgba(243,239,228,0.18) !important;
            border-radius: 12px !important;
        }}
        section[data-testid="stSidebar"] button:hover {{ border-color: {_ACCENT} !important; }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 12px !important;
            border-color: rgba(30,30,28,0.15) !important;
            background-color: #FFFFFF;
        }}

        .ts-bubble-user {{
            background: {_ACCENT}; color: white; border-radius: 12px 12px 2px 12px;
            padding: 0.55rem 1rem; margin: 0.35rem 0 0.35rem auto; max-width: 78%;
            width: fit-content; text-align: left;
        }}
        .ts-bubble-agent {{
            background: #FFFFFF; border: 1px solid rgba(30,30,28,0.15);
            border-radius: 12px 12px 12px 2px; padding: 0.65rem 1rem;
            margin: 0.35rem auto 0.35rem 0; max-width: 85%; width: fit-content;
        }}
        .ts-badge {{
            display: inline-block; border-radius: 999px; padding: 0.1rem 0.65rem;
            font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em;
        }}
        .ts-recommend {{
            background: rgba(255,106,19,0.10); border: 1px solid {_ACCENT};
            border-radius: 12px; padding: 0.75rem 1rem; margin-top: 0.5rem;
        }}
        .ts-status-dot {{
            display: inline-block; width: 9px; height: 9px; border-radius: 50%;
            margin-right: 0.4rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Graph / session plumbing (unchanged behaviour from the previous UI)
# ---------------------------------------------------------------------------


@st.cache_resource
def _shared_graph():
    """One compiled graph + one `InMemoryStore`, shared by every browser
    session that hits this Streamlit *process* (`st.cache_resource` caches
    process-wide, unlike `st.session_state` which is per-session). That's
    deliberate: the country/currency prefs store (docs/DESIGN.md §6) is meant to
    persist "across requests in the same process", not just within one
    browser tab — each session still gets its own `thread_id`/`user_id` below,
    so separate conversations never cross-talk, only the prefs do.
    """
    return build_graph(store=InMemoryStore())


def _new_thread_id() -> str:
    return str(uuid.uuid4())


def _init_session_state() -> None:
    st.session_state.setdefault("user_id", str(uuid.uuid4()))
    st.session_state.setdefault("thread_id", _new_thread_id())
    st.session_state.setdefault("pending_questions", None)  # list[str] | None
    st.session_state.setdefault("final_state", None)  # dict | None once the run reaches END
    st.session_state.setdefault("clarify_round", 0)
    # The chat transcript this UI adds on top of the unchanged session state
    # above: a list of {"role": "user", "text": ...} or
    # {"role": "agent", "kind": "questions"|"brief", ...} entries, rendered
    # in order every rerun.
    st.session_state.setdefault("chat", [])


def _reset_thread() -> None:
    st.session_state.thread_id = _new_thread_id()
    st.session_state.pending_questions = None
    st.session_state.final_state = None
    st.session_state.clarify_round = 0
    st.session_state.chat = []


def _run_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id, "user_id": st.session_state.user_id}}


def _invoke_or_show_quota_error(call):
    """Run `call()`, the same clean way every graph entry point below needs:
    if every model in LLM_MODELS is quota-exhausted, or LLM_MODELS is empty/
    every model is unavailable/misconfigured, show the one-line message (no
    traceback) and stop this interaction rather than rendering a
    half-finished result."""
    try:
        return call()
    except QuotaExhaustedError:
        st.error(quota_exhausted_message())
        st.stop()
    except ModelConfigError as exc:
        st.error(str(exc))
        st.stop()


def _consume_stream(stream) -> dict:
    """Drive one `graph.stream(..., stream_mode="updates")` call, updating a
    live `st.status` as each node fires, and return a result dict shaped
    exactly like `graph.invoke(...)`'s return value (`{"__interrupt__": ...}`
    when paused, otherwise the full final state) so the rest of this module
    doesn't need to know streaming was involved at all.
    """
    graph = _shared_graph()
    interrupt_payload = None
    shown_labels: list[str] = []
    with st.status("Working…", expanded=True) as status:
        for update in stream:
            for node_name in update:
                if node_name == "__interrupt__":
                    interrupt_payload = update[node_name]
                    continue
                label = _NODE_LABELS.get(node_name)
                if label and label not in shown_labels:
                    shown_labels.append(label)
                    status.update(label=label)
                    st.write(f"✓ {label}")
        status.update(label="Paused for input" if interrupt_payload is not None else "Done", state="complete")

    if interrupt_payload is not None:
        return {"__interrupt__": interrupt_payload}
    return dict(graph.get_state(_run_config()).values)


def _handle_result(result: dict) -> None:
    """Shared by every graph entry point: either the graph paused again at
    `clarify` (store the new questions + add them to the chat transcript) or
    it reached END (store the final state + add the brief to the transcript).
    """
    if "__interrupt__" in result:
        questions = result["__interrupt__"][0].value.get("questions", [])
        st.session_state.pending_questions = questions
        st.session_state.clarify_round += 1
        st.session_state.final_state = None
        st.session_state.chat.append({"role": "agent", "kind": "questions", "questions": questions})
    else:
        st.session_state.pending_questions = None
        st.session_state.final_state = result
        st.session_state.chat.append({"role": "agent", "kind": "brief", "state": result})


def _start_new_run(raw_input: str, status_dot) -> None:
    _reset_thread()
    st.session_state.chat.append({"role": "user", "text": raw_input})
    status_dot.markdown(_status_dot_html("Running", _ACCENT), unsafe_allow_html=True)
    with st.container():
        st.markdown(f'<div class="ts-bubble-user">{html.escape(raw_input)}</div>', unsafe_allow_html=True)
        graph = _shared_graph()
        result = _invoke_or_show_quota_error(
            lambda: _consume_stream(graph.stream({"raw_input": raw_input}, _run_config(), stream_mode="updates"))
        )
        _handle_result(result)
    st.rerun()


def _submit_answers(answers: dict, status_dot) -> None:
    status_dot.markdown(_status_dot_html("Running", _ACCENT), unsafe_allow_html=True)
    st.session_state.chat.append({"role": "user", "text": "; ".join(a for a in answers.values() if a)})
    with st.container():
        st.markdown(
            f'<div class="ts-bubble-user">{html.escape("; ".join(a for a in answers.values() if a))}</div>',
            unsafe_allow_html=True,
        )
        graph = _shared_graph()
        result = _invoke_or_show_quota_error(
            lambda: _consume_stream(graph.stream(Command(resume=answers), _run_config(), stream_mode="updates"))
        )
        _handle_result(result)
    st.rerun()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _status_dot_html(label: str, color: str) -> str:
    return f'<span class="ts-status-dot" style="background:{color};"></span>{label}'


def _render_sidebar() -> Optional[str]:
    clicked_example = None
    with st.sidebar:
        st.markdown("## Talent Scout")

        mode = scout_config.SCOUT_MODE.upper()
        mode_color = _ACCENT if mode == "LIVE" else "#4A4A46"
        st.markdown(
            f'<span class="ts-badge" style="background:{mode_color};color:{_BG};">{mode}</span>',
            unsafe_allow_html=True,
        )

        models = ", ".join(scout_config.LLM_MODELS) if scout_config.LLM_MODELS else "mock model (no live models configured)"
        st.caption(f"Model chain: {models}")

        st.markdown("#### Try an example")
        for example in _EXAMPLES:
            if st.button(example, key=f"example_{example}", use_container_width=True):
                clicked_example = example

        st.markdown("---")
        if st.button("↻ New run", key="new_run", use_container_width=True):
            _reset_thread()
            st.rerun()

    return clicked_example


def _render_chat_history() -> None:
    if not st.session_state.chat:
        st.markdown(
            '<div class="ts-bubble-agent">Describe a role and location to get started '
            '(e.g. "Data Analyst, Bangalore"), or try an example from the sidebar.</div>',
            unsafe_allow_html=True,
        )
        return

    for entry in st.session_state.chat:
        if entry["role"] == "user":
            st.markdown(f'<div class="ts-bubble-user">{html.escape(entry["text"])}</div>', unsafe_allow_html=True)
        elif entry["kind"] == "questions":
            st.markdown('<div class="ts-bubble-agent">A couple of clarifying questions:</div>', unsafe_allow_html=True)
        elif entry["kind"] == "brief":
            _render_brief_message(entry["state"])


def _render_clarify_form(status_dot) -> None:
    with st.form(f"clarify_form_{st.session_state.clarify_round}"):
        answers: dict[str, str] = {}
        for i, question in enumerate(st.session_state.pending_questions):
            answers[question] = st.text_input(question, key=f"clarify_{st.session_state.clarify_round}_{i}")
        submitted = st.form_submit_button("Submit answers", type="primary")
    if submitted:
        _submit_answers(answers, status_dot)


def _render_brief_message(state: dict) -> None:
    brief = state.get("brief")
    if brief is None:
        st.markdown(
            '<div class="ts-bubble-agent">⚠ The run finished without producing a brief. '
            "See Details for assumptions/errors.</div>",
            unsafe_allow_html=True,
        )
        return

    stats = state.get("stats")
    skills = state.get("skills") or []

    with st.container(border=True):
        st.markdown(f"#### {brief.role} — {brief.location}")
        st.write(brief.summary)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Relevant postings", stats.n_relevant if stats else "—")
        median_text = (
            format_money(stats.salary_median, stats.currency)
            if stats and stats.salary_median is not None
            else "insufficient data"
        )
        c2.metric("Median salary", median_text)
        c3.metric("Posted last 7 days", f"{stats.pct_last_7d:.0f}%" if stats else "—")
        dot = _OUTLOOK_DOT.get(brief.outlook.level, "")
        c4.metric("Outlook", f"{dot} {brief.outlook.level}")
        st.caption(brief.outlook.reason)

        if skills:
            top10 = skills[:10]
            chart_df = pd.DataFrame({"Skill": [s.name for s in top10], "% of postings": [s.pct for s in top10]})
            st.bar_chart(chart_df, x="Skill", y="% of postings", horizontal=True, color=_ACCENT)

        if brief.insights:
            st.markdown("**Insights**")
            for insight in brief.insights:
                color = _CONFIDENCE_COLOR.get(insight.confidence, "#4A4A46")
                with st.container(border=True):
                    st.markdown(
                        f'<span class="ts-badge" style="background:{color};color:white;">{insight.confidence}</span> '
                        f'<span style="opacity:0.6;font-size:0.8rem;">{insight.dimension} · n={insight.n_postings}</span>',
                        unsafe_allow_html=True,
                    )
                    st.write(insight.text)

        st.markdown(
            '<div class="ts-recommend">'
            f"<b>Recommended title:</b> {html.escape(brief.recommendations.job_title)}<br>"
            f"<b>Salary band:</b> {html.escape(brief.recommendations.salary_band)}<br>"
            f'<b>Top skills:</b> {html.escape(", ".join(brief.recommendations.top_skills) or "—")}'
            "</div>",
            unsafe_allow_html=True,
        )


def _render_details_panel(status_dot_placeholder) -> None:
    st.markdown("#### Details")

    state = st.session_state.final_state or {}
    request = state.get("request")
    brief = state.get("brief")

    if st.session_state.pending_questions:
        status_dot_placeholder.markdown(_status_dot_html("Waiting for answers", "#E8A400"), unsafe_allow_html=True)
    elif st.session_state.final_state is not None:
        status_dot_placeholder.markdown(_status_dot_html("Done", "#1E8E3E"), unsafe_allow_html=True)
    else:
        status_dot_placeholder.markdown(_status_dot_html("Ready", "#8A8A86"), unsafe_allow_html=True)

    if request is not None:
        st.write(f"**Role:** {request.role}")
        st.write(f"**Location:** {request.location}")
        st.write(f"**Country:** {request.country or '—'}")
    else:
        st.caption("No request parsed yet.")

    postings = state.get("postings")
    st.write(f"**Postings analysed:** {len(postings) if postings is not None else '—'}")
    st.write(f"**Fetch attempts:** {state.get('fetch_attempts', '—')}")
    st.write(f"**Model used:** {(brief.run_notes.model_used if brief else None) or '—'}")

    adzuna_stats = get_cached_adzuna_stats(st.session_state.thread_id)
    if adzuna_stats["calls"]:
        st.write(f"**Adzuna calls:** {adzuna_stats['calls']} ({adzuna_stats['cache_hits']} cached)")
    else:
        st.write("**Adzuna calls:** — (mock mode)")

    assumptions = state.get("assumptions") or []
    errors = state.get("api_errors") or []
    if assumptions or errors:
        with st.expander("Assumptions & errors", expanded=False):
            for a in assumptions:
                st.write(f"- {a}")
            for e in errors:
                st.write(f"- (error) {e}")

    if brief is not None:
        st.download_button(
            "⬇ brief.json",
            data=brief.model_dump_json(indent=2),
            file_name="brief.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "⬇ brief.md",
            data=render_brief(brief),
            file_name="brief.md",
            mime="text/markdown",
            use_container_width=True,
        )


def main() -> None:
    _init_session_state()
    _inject_css()

    example_clicked = _render_sidebar()

    center, right = st.columns([0.65, 0.35], gap="large")

    with right:
        status_dot_placeholder = st.empty()
        _render_details_panel(status_dot_placeholder)

    with center:
        _render_chat_history()
        if st.session_state.pending_questions:
            _render_clarify_form(status_dot_placeholder)

    chat_text = st.chat_input("Describe a role and location…")
    submitted_text = (example_clicked or chat_text or "").strip()
    if submitted_text:
        with center:
            _start_new_run(submitted_text, status_dot_placeholder)


if __name__ == "__main__":
    main()
