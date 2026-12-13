"""Streamlit UI for the Talent Market Scout Agent — a framed three-panel
workspace (dark sidebar, cream chat + details panels, orange accent,
monospace, all inset in a dark rounded frame on a warm beige canvas).
Presentation only: every behaviour this file relies on (pause/resume on
`thread_id`, the agent<->tools search loop, analysis, write_brief) is
unchanged — this module just streams the graph's own node updates into a
friendlier progress view and renders the same `AgentState`/`MarketBrief`
data as cards instead of raw Markdown.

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

The "Details" panel always reads `graph.get_state(_run_config()).values`
directly (not just `st.session_state.final_state`), so the parsed request
is visible even while paused mid-clarify, not only once the run finishes.

Runs entirely in `SCOUT_MODE=mock` by default (see `src/scout/config.py`) —
nothing here touches `GOOGLE_API_KEY`/`ADZUNA_APP_ID`, so it works with no
`.env` at all. The matching native-widget theme (orange, not Streamlit's
default red, for focus rings and `type="primary"` buttons) lives in
`.streamlit/config.toml`.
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
# Palette + copy constants
# ---------------------------------------------------------------------------

_OUTER_BG = "#C9BFA5"       # beige canvas behind the frame
_FRAME_BG = "#141413"       # the dark frame itself
_SIDEBAR_BG = "#1E1E1C"
_PANEL_BG = "#F3EFE4"       # centre/right panel cream
_CARD_BG = "#FAF8F2"        # agent message / insight card cream (slightly lighter)
_DIVIDER = "#E2DCCD"
_MUTED = "#8A8577"
_ACCENT = "#FF6A13"
_INK = "#1E1E1C"

_OUTLOOK_DOT = {"Favourable": "\U0001F7E2", "Competitive": "\U0001F7E1", "Hard to fill": "\U0001F534"}
_CONFIDENCE_COLOR = {"High": "#1E8E3E", "Medium": "#E8A400", "Low": "#B3261E"}
_STATUS_COLOR = {"Waiting for answers": "#E8A400", "Running": _ACCENT, "Done": "#1E8E3E", "Ready": _MUTED}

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
            font-size: 13px;
            line-height: 1.55;
        }}
        h1, h2, h3, h4, h5 {{ font-family: 'JetBrains Mono', monospace !important; }}
        /* Icon glyphs (sidebar collapse arrow, etc.) render from a ligature
        icon font keyed on their own font-family - the monospace override
        above broke that, showing the icon's literal name ("keyboard_double_
        arrow_left") as text instead of the glyph. Exclude them explicitly. */
        [data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}

        /* Restore the visual hierarchy the blanket 13px override above
        otherwise flattens: metric values should read as the headline
        number on each card, and the sidebar app title is 18px per spec. */
        [data-testid="stMetricValue"] {{ font-size: 22px !important; font-weight: 700 !important; }}
        [data-testid="stMetricLabel"] p {{
            font-size: 11px !important; color: {_MUTED} !important;
            text-transform: uppercase; letter-spacing: 0.03em;
        }}
        section[data-testid="stSidebar"] h2 {{ font-size: 18px !important; }}

        #MainMenu, header[data-testid="stHeader"], footer {{ visibility: hidden; height: 0; }}
        [data-testid="stToolbar"] {{ display: none; }}

        /* ---- Outer canvas + dark frame -------------------------------- */
        html, body {{ background: {_OUTER_BG}; }}
        .stApp {{ background-color: {_OUTER_BG}; color: {_INK}; }}

        [data-testid="stAppViewContainer"] {{
            background: {_FRAME_BG};
            border-radius: 20px;
            padding: 10px;
            margin: 12px;
            height: calc(100vh - 24px);
            gap: 8px;
            box-sizing: border-box;
        }}

        /* ---- Sidebar panel --------------------------------------------- */
        section[data-testid="stSidebar"] {{
            background-color: {_SIDEBAR_BG} !important;
            border-radius: 12px;
        }}
        section[data-testid="stSidebar"] * {{ color: {_PANEL_BG} !important; }}
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ padding-top: 8px; }}

        /* Nav-style example-request list (scoped via st.container(key=...)) */
        .st-key-example_nav button {{
            background: transparent !important;
            border: none !important;
            border-radius: 8px !important;
            text-align: left !important;
            justify-content: flex-start !important;
            padding: 8px 12px !important;
            font-size: 13px !important;
        }}
        .st-key-example_nav button p {{ text-align: left !important; }}
        .st-key-example_nav button:hover {{
            background: rgba(255,106,19,0.15) !important;
            color: {_ACCENT} !important;
        }}
        .st-key-example_nav button:hover p {{ color: {_ACCENT} !important; }}

        .st-key-new_run_nav button {{
            background: #2C2C29 !important;
            border: 1px solid rgba(243,239,228,0.18) !important;
            border-radius: 8px !important;
        }}
        .st-key-new_run_nav button:hover {{ border-color: {_ACCENT} !important; }}

        /* ---- Main area: #stMain holds the chat panel + input panel ----
        #stMain is Streamlit's own flex column (stMainBlockContainer, an
        unnamed spacer, stBottom); by default the *spacer* absorbs all the
        extra height, leaving stMainBlockContainer shrink-wrapped to its
        content with a visible gap of frame-background above the input bar.
        This chain makes stMainBlockContainer (and the column row inside it)
        grow to fill that space instead, so the two panels' cream
        backgrounds reach all the way down to the input panel. */
        #stMain {{ background: transparent; gap: 8px; }}
        [data-testid="stMainBlockContainer"] {{
            background: transparent;
            padding: 0 !important;
            flex: 1 1 auto;
            min-height: 0;
            display: flex;
            flex-direction: column;
        }}
        [data-testid="stMainBlockContainer"] + div {{ flex: 0 0 0 !important; }}
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {{
            flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column;
        }}
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {{
            flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column;
        }}
        [data-testid="stBottom"] {{ background: transparent !important; }}
        [data-testid="stBottomBlockContainer"] {{
            background: {_PANEL_BG};
            border-radius: 12px;
            padding: 12px 16px 16px 16px !important;
            max-width: 64%;
            margin-left: 0;
        }}

        /* ---- The two TOP-LEVEL columns (centre / details) -------------
        Each is its own independent rounded cream panel (not one shared
        card) so there's a genuine 8px gap between them, and each scrolls on
        its own once its content overflows. Scoped with this exact ancestor
        chain (not a bare `[data-testid="stColumn"]`, which also matches the
        unrelated nested `st.columns()` calls inside the panel header /
        metrics / download buttons - this chain only reaches as deep as the
        ONE outermost `st.columns()` call, in `main()`). */
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
        > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {{
            gap: 8px !important; align-items: stretch; flex: 1 1 auto; min-height: 0;
        }}
        [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"]
        > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"]
        > [data-testid="stColumn"] {{
            background: {_PANEL_BG};
            border-radius: 12px;
            height: 100%;
            overflow-y: auto;
        }}

        /* ---- Panel header row (built from st.columns + markdown + <hr>
        in _panel_header(), not a single wrapping element, so these target
        the specific pieces directly rather than a ".ts-panel-header" parent
        that doesn't exist in the DOM). ------------------------------------ */
        .ts-title {{ font-size: 15px; font-weight: 500; color: {_INK}; }}
        .ts-panel-header-icons button {{
            border-radius: 8px !important; border: 1px solid {_DIVIDER} !important;
            background: {_CARD_BG} !important;
        }}
        .ts-panel-header-icons button:hover {{ border-color: {_ACCENT} !important; color: {_ACCENT} !important; }}
        .ts-panel-body {{ padding: 0 16px 16px 16px; }}

        /* ---- Chat bubbles ----------------------------------------------- */
        .ts-bubble-user {{
            background: {_ACCENT}; color: white; border-radius: 12px 12px 2px 12px;
            padding: 10px 14px; margin: 0 0 12px auto; max-width: 70%;
            width: fit-content; font-size: 13px;
        }}
        .ts-bubble-agent {{
            background: {_CARD_BG}; border: 1px solid {_DIVIDER};
            border-radius: 12px 12px 12px 2px; padding: 14px;
            margin: 0 auto 12px 0; max-width: 85%; width: fit-content;
        }}
        .ts-thinking {{
            text-align: center; color: {_MUTED}; font-size: 11px; margin: 12px 0;
        }}

        /* ---- Badges / pills --------------------------------------------- */
        .ts-badge {{
            display: inline-block; border-radius: 999px; padding: 2px 10px;
            font-size: 11px; font-weight: 700; letter-spacing: 0.03em;
        }}
        .ts-chip {{
            display: inline-block; border-radius: 999px; padding: 2px 10px;
            font-size: 11px; border: 1px solid {_DIVIDER}; color: {_MUTED};
            margin-right: 6px; background: {_CARD_BG};
        }}
        .ts-recommend {{
            background: rgba(255,106,19,0.10); border: 1px solid {_ACCENT};
            border-radius: 12px; padding: 12px 16px; margin-top: 12px; font-size: 13px;
        }}
        .ts-status-dot {{
            display: inline-block; width: 8px; height: 8px; border-radius: 50%;
            margin-right: 6px;
        }}

        /* ---- Details panel fields ---------------------------------------- */
        .ts-field {{ padding: 8px 0; border-bottom: 1px solid {_DIVIDER}; }}
        .ts-field:last-child {{ border-bottom: none; }}
        .ts-field-label {{ font-size: 11px; color: {_MUTED}; margin-bottom: 2px; }}
        .ts-field-value {{ font-size: 13px; color: {_INK}; }}

        /* ---- Chat input row: borderless field + orange square send ------
        "Borderless" = no visible border line; the field is still legible
        thanks to a light fill, just without the 1px outline a bare input
        would otherwise get. */
        [data-testid="stChatInput"] {{
            background: #FFFFFF !important; border: none !important;
            border-radius: 10px !important;
        }}
        [data-testid="stChatInputTextArea"] {{
            background: transparent !important; border: none !important;
            box-shadow: none !important; font-size: 13px !important;
        }}
        [data-testid="stChatInputSubmitButton"] {{
            background: {_ACCENT} !important; border-radius: 10px !important;
            width: 36px !important; height: 36px !important;
        }}
        [data-testid="stChatInputSubmitButton"] svg {{ fill: white !important; color: white !important; }}

        /* ---- Clarify form: readable dark labels, orange focus ----------- */
        [data-testid="stForm"] label p {{ color: {_INK} !important; font-size: 13px !important; }}
        [data-testid="stForm"] input {{
            background: #FFFFFF !important; border: 1px solid {_DIVIDER} !important;
        }}
        [data-testid="stForm"] input:focus {{ border-color: {_ACCENT} !important; box-shadow: 0 0 0 1px {_ACCENT} !important; }}
        [data-testid="stForm"] button[kind="primaryFormSubmit"],
        [data-testid="stForm"] button[kind="primary"] {{
            background: {_ACCENT} !important; border-color: {_ACCENT} !important;
        }}

        div[data-testid="stVerticalBlockBorderWrapper"] {{
            border-radius: 12px !important;
            border-color: {_DIVIDER} !important;
            background-color: {_CARD_BG};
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


def _current_state() -> dict:
    """The live checkpointed state for this thread — unlike
    `st.session_state.final_state` (only set once a run reaches END or
    pauses), this reflects the request/stats/etc. that have been resolved
    *so far*, including mid-clarify-pause, so the Details panel can show the
    parsed request immediately rather than only after the whole run finishes.
    `{}` for a thread that has never been invoked (fresh session)."""
    graph = _shared_graph()
    return dict(graph.get_state(_run_config()).values)


def _invoke_or_show_quota_error(call):
    """Run `call()`, the same clean way every graph entry point below needs:
    if every model in LLM_MODELS is quota-exhausted, or LLM_MODELS is empty/
    every model is unavailable/misconfigured, show the one-line message (no
    traceback) and stop this interaction rather than rendering a
    half-finished result."""
    try:
        return call()
    except QuotaExhaustedError:
        st.markdown(
            f'<div class="ts-bubble-agent" style="border-color:{_ACCENT};">'
            f"⚠ {html.escape(quota_exhausted_message())}</div>",
            unsafe_allow_html=True,
        )
        st.stop()
    except ModelConfigError as exc:
        st.markdown(
            f'<div class="ts-bubble-agent" style="border-color:{_ACCENT};">'
            f"⚠ {html.escape(str(exc))}</div>",
            unsafe_allow_html=True,
        )
        st.stop()


def _consume_stream(stream) -> dict:
    """Drive one `graph.stream(..., stream_mode="updates")` call, updating a
    live `st.status` as each node fires, and return a result dict shaped
    exactly like `graph.invoke(...)`'s return value (`{"__interrupt__": ...}`
    when paused, otherwise the full final state) so the rest of this module
    doesn't need to know streaming was involved at all.
    """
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
    return _current_state()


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
    status_dot.markdown(_status_dot_html("Running"), unsafe_allow_html=True)
    st.markdown(f'<div class="ts-bubble-user">{html.escape(raw_input)}</div>', unsafe_allow_html=True)
    graph = _shared_graph()
    result = _invoke_or_show_quota_error(
        lambda: _consume_stream(graph.stream({"raw_input": raw_input}, _run_config(), stream_mode="updates"))
    )
    _handle_result(result)
    st.rerun()


def _submit_answers(answers: dict, status_dot) -> None:
    status_dot.markdown(_status_dot_html("Running"), unsafe_allow_html=True)
    answer_text = "; ".join(a for a in answers.values() if a)
    st.session_state.chat.append({"role": "user", "text": answer_text})
    st.markdown(f'<div class="ts-bubble-user">{html.escape(answer_text)}</div>', unsafe_allow_html=True)
    graph = _shared_graph()
    result = _invoke_or_show_quota_error(
        lambda: _consume_stream(graph.stream(Command(resume=answers), _run_config(), stream_mode="updates"))
    )
    _handle_result(result)
    st.rerun()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _status_dot_html(label: str) -> str:
    color = _STATUS_COLOR.get(label, _MUTED)
    return f'<span class="ts-status-dot" style="background:{color};"></span>{label}'


def _panel_header(title: str, icon_label: str, icon_key: str) -> bool:
    """One header row shared by the centre and right panels: title on the
    left, a small icon button on the right, 1px divider below. Returns True
    the one rerun the icon button is clicked."""
    left, right = st.columns([0.8, 0.2])
    with left:
        st.markdown(f'<div class="ts-title" style="padding-top:18px;">{html.escape(title)}</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="ts-panel-header-icons" style="padding-top:10px;">', unsafe_allow_html=True)
        clicked = st.button(icon_label, key=icon_key)
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown(f'<hr style="border-color:{_DIVIDER};margin:0 0 16px 0;" />', unsafe_allow_html=True)
    return clicked


def _render_sidebar() -> Optional[str]:
    clicked_example = None
    with st.sidebar:
        st.markdown("## ✦ Talent Scout")

        with st.container(key="example_nav"):
            for example in _EXAMPLES:
                if st.button(f"▸  {example}", key=f"example_{example}", use_container_width=True):
                    clicked_example = example

        with st.container(key="new_run_nav"):
            if st.button("↻  New run", key="new_run", use_container_width=True):
                _reset_thread()
                st.rerun()

        st.markdown("<div style='flex-grow:1;min-height:200px;'></div>", unsafe_allow_html=True)

        mode = scout_config.SCOUT_MODE.upper()
        mode_color = _ACCENT if mode == "LIVE" else "#4A4A46"
        st.markdown(
            f'<div style="margin-top:24px;">'
            f'<span class="ts-badge" style="background:{mode_color};color:{_PANEL_BG};">{mode}</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        models = ", ".join(scout_config.LLM_MODELS) if scout_config.LLM_MODELS else "mock model (no live models configured)"
        st.markdown(f'<div style="font-size:11px;color:{_MUTED};margin-top:4px;">Model: {html.escape(models)}</div>', unsafe_allow_html=True)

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
            st.markdown(
                '<div class="ts-bubble-agent">A couple of clarifying questions before searching:</div>',
                unsafe_allow_html=True,
            )
        elif entry["kind"] == "brief":
            _render_brief_message(entry["state"])


def _render_clarify_form(status_dot) -> None:
    with st.container():
        st.markdown('<div class="ts-bubble-agent" style="max-width:100%;width:auto;">', unsafe_allow_html=True)
        with st.form(f"clarify_form_{st.session_state.clarify_round}"):
            answers: dict[str, str] = {}
            for i, question in enumerate(st.session_state.pending_questions):
                answers[question] = st.text_input(question, key=f"clarify_{st.session_state.clarify_round}_{i}")
            submitted = st.form_submit_button("Submit answers", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)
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
        st.markdown(f"**{brief.role} — {brief.location}**")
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
                        f'<span style="opacity:0.6;font-size:11px;">{insight.dimension} · n={insight.n_postings}</span>',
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


def _field(label: str, value: str) -> None:
    st.markdown(
        f'<div class="ts-field"><div class="ts-field-label">{html.escape(label)}</div>'
        f'<div class="ts-field-value">{html.escape(str(value))}</div></div>',
        unsafe_allow_html=True,
    )


def _render_details_panel(status_dot_placeholder) -> None:
    state = _current_state()
    request = state.get("request")
    brief = state.get("brief")

    if st.session_state.pending_questions:
        status_label = "Waiting for answers"
    elif st.session_state.final_state is not None:
        status_label = "Done"
    else:
        status_label = "Ready"
    status_dot_placeholder.markdown(_status_dot_html(status_label), unsafe_allow_html=True)

    if request is not None:
        _field("Role", request.role)
        _field("Location", request.location)
        _field("Country", request.country or "—")
    else:
        st.markdown(f'<div style="color:{_MUTED};font-size:13px;padding:8px 0;">No request parsed yet.</div>', unsafe_allow_html=True)

    _field("Status", status_label)

    postings = state.get("postings")
    _field("Postings analysed", len(postings) if postings is not None else "—")
    _field("Fetch attempts", state.get("fetch_attempts", "—"))
    _field("Model used", (brief.run_notes.model_used if brief else None) or "—")

    adzuna_stats = get_cached_adzuna_stats(st.session_state.thread_id)
    adzuna_text = f"{adzuna_stats['calls']} ({adzuna_stats['cache_hits']} cached)" if adzuna_stats["calls"] else "— (mock mode)"
    _field("Adzuna calls", adzuna_text)

    assumptions = state.get("assumptions") or []
    errors = state.get("api_errors") or []
    if assumptions or errors:
        with st.expander("Assumptions", expanded=False):
            for a in assumptions:
                st.write(f"- {a}")
            for e in errors:
                st.write(f"- (error) {e}")

    if brief is not None:
        st.markdown('<div style="margin-top:12px;font-size:11px;color:#8A8577;">DOWNLOADS</div>', unsafe_allow_html=True)
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "⬇ JSON", data=brief.model_dump_json(indent=2), file_name="brief.json",
            mime="application/json", use_container_width=True,
        )
        dl2.download_button(
            "⬇ MD", data=render_brief(brief), file_name="brief.md",
            mime="text/markdown", use_container_width=True,
        )


def _render_input_chips() -> None:
    mode = scout_config.SCOUT_MODE.upper()
    models = ", ".join(scout_config.LLM_MODELS) if scout_config.LLM_MODELS else "mock"
    st.markdown(
        f'<div style="padding:4px 0 8px 0;">'
        f'<span class="ts-chip">{mode}</span>'
        f'<span class="ts-chip">{html.escape(models)}</span>'
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    _init_session_state()
    _inject_css()

    example_clicked = _render_sidebar()

    center, right = st.columns([0.65, 0.35])

    with right:
        if _panel_header("Details", "↻", "details_refresh"):
            st.rerun()
        with st.container():
            st.markdown('<div class="ts-panel-body">', unsafe_allow_html=True)
            status_dot_placeholder = st.empty()
            _render_details_panel(status_dot_placeholder)
            st.markdown("</div>", unsafe_allow_html=True)

    with center:
        if _panel_header("Talent Market Brief", "↻", "center_refresh"):
            _reset_thread()
            st.rerun()
        st.markdown('<div class="ts-panel-body">', unsafe_allow_html=True)
        _render_chat_history()
        if st.session_state.pending_questions:
            _render_clarify_form(status_dot_placeholder)
        _render_input_chips()
        st.markdown("</div>", unsafe_allow_html=True)

    chat_text = st.chat_input(
        "Describe a role and location…",
        disabled=bool(st.session_state.pending_questions),
    )
    submitted_text = (example_clicked or chat_text or "").strip()
    if submitted_text and not st.session_state.pending_questions:
        with center:
            _start_new_run(submitted_text, status_dot_placeholder)


if __name__ == "__main__":
    main()
