"""Streamlit UI for the Talent Market Scout Agent (docs/DESIGN.md §6 Phase 6 extra).

Same mental model as `cli.py`'s resume loop, adapted to Streamlit's
rerun-the-whole-script-on-every-interaction execution model:

- `cli.py` can literally `while "__interrupt__" in result: ...` because it
  owns the process and blocks on `input()`.
- Streamlit can't block mid-script for a browser round-trip, so the "loop"
  is instead spread across reruns: each click (`st.form_submit_button`)
  triggers one `graph.invoke(...)`/`graph.invoke(Command(resume=...))` call,
  and whatever the result was (`__interrupt__` again, or a finished state)
  is stashed in `st.session_state` so the *next* rerun knows whether to draw
  the clarifying-questions form again or the final brief.

Runs entirely in `SCOUT_MODE=mock` by default (see `src/scout/config.py`) —
nothing here touches `GOOGLE_API_KEY`/`ADZUNA_APP_ID`, so it works with no
`.env` at all.
"""

from __future__ import annotations

import uuid

import streamlit as st
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from src.scout import config as scout_config
from src.scout.graph import build_graph
from src.scout.llm import ModelConfigError, QuotaExhaustedError, quota_exhausted_message
from src.scout.render import render_brief

st.set_page_config(page_title="Talent Market Scout", page_icon="\U0001F50D", layout="wide")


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
    """A fresh `thread_id` per run (docs/DESIGN.md §2: pause/resume happens on one
    `thread_id`; a *new* request should not resume a previous, possibly
    already-finished, run)."""
    return str(uuid.uuid4())


def _init_session_state() -> None:
    # One user_id per browser session (not per request) — this is the key
    # `nodes/intake.py` stores/reads country+currency prefs under, so the
    # *next* request in the same session/process can reuse them without
    # asking again. See `graph.py::build_graph`'s `store` docstring.
    st.session_state.setdefault("user_id", str(uuid.uuid4()))
    st.session_state.setdefault("thread_id", _new_thread_id())
    st.session_state.setdefault("pending_questions", None)  # list[str] | None
    st.session_state.setdefault("final_state", None)  # dict | None once the run reaches END
    st.session_state.setdefault("raw_input", "")
    # Bumped each time new clarify questions are stored, so the text_input
    # widget keys below don't collide across rounds (Streamlit would otherwise
    # keep round 1's typed answer showing under round 2's differently-worded
    # question, since both used the same key).
    st.session_state.setdefault("clarify_round", 0)


def _run_config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id, "user_id": st.session_state.user_id}}


def _invoke_or_show_quota_error(invoke):
    """Run one `graph.invoke(...)` call, the same clean way both call sites
    below need: if every model in LLM_MODELS is quota-exhausted, or
    LLM_MODELS is empty/every model is unavailable/misconfigured, show the
    one-line message (no traceback) and stop this interaction rather than
    rendering a half-finished result."""
    try:
        return invoke()
    except QuotaExhaustedError:
        st.error(quota_exhausted_message())
        st.stop()
    except ModelConfigError as exc:
        # The message is already the exact line to show (see llm.py's raise sites).
        st.error(str(exc))
        st.stop()


def _handle_result(result: dict) -> None:
    """Shared by the first invoke and every resume: either the graph paused
    again at `clarify` (store the new questions for the next rerun to render
    as inputs) or it reached END (store the final state for rendering)."""
    if "__interrupt__" in result:
        st.session_state.pending_questions = result["__interrupt__"][0].value.get("questions", [])
        st.session_state.clarify_round += 1
        st.session_state.final_state = None
    else:
        st.session_state.pending_questions = None
        st.session_state.final_state = result


def _render_brief_section(final_state: dict) -> None:
    brief = final_state.get("brief")
    if brief is None:
        st.warning("The run finished without producing a brief. See assumptions/errors below.")
    else:
        st.markdown(render_brief(brief))
        st.download_button(
            "Download brief.json",
            data=brief.model_dump_json(indent=2),
            file_name="brief.json",
            mime="application/json",
        )

    assumptions = final_state.get("assumptions") or []
    errors = final_state.get("api_errors") or []
    if assumptions or errors:
        with st.expander("Assumptions & errors logged during this run"):
            for a in assumptions:
                st.write(f"- {a}")
            for e in errors:
                st.write(f"- (error) {e}")


def main() -> None:
    _init_session_state()
    graph = _shared_graph()

    st.title("Talent Market Scout")
    st.caption(
        f"SCOUT_MODE={scout_config.SCOUT_MODE} · thread_id={st.session_state.thread_id[:8]}… "
        f"· user_id={st.session_state.user_id[:8]}…"
    )

    with st.sidebar:
        st.subheader("Session")
        st.write("Each 'Scout the market' click starts a fresh conversation thread_id; "
                 "your user_id (and any remembered country/currency) stays the same.")
        if st.button("Start a brand-new session"):
            for key in ("user_id", "thread_id", "pending_questions", "final_state", "raw_input"):
                st.session_state.pop(key, None)
            st.rerun()

    with st.form("hiring_request_form", clear_on_submit=False):
        raw_input = st.text_input(
            "Hiring request",
            value=st.session_state.raw_input,
            placeholder="e.g. Data Analyst, Bangalore",
        )
        submitted = st.form_submit_button("Scout the market")

    if submitted and raw_input.strip():
        st.session_state.raw_input = raw_input.strip()
        st.session_state.thread_id = _new_thread_id()
        st.session_state.pending_questions = None
        st.session_state.final_state = None
        st.session_state.clarify_round = 0
        with st.spinner("Reading the request…"):
            result = _invoke_or_show_quota_error(
                lambda: graph.invoke({"raw_input": st.session_state.raw_input}, _run_config())
            )
        _handle_result(result)
        st.rerun()

    if st.session_state.pending_questions:
        st.subheader("A couple of clarifying questions")
        with st.form("clarify_form"):
            answers: dict[str, str] = {}
            for i, question in enumerate(st.session_state.pending_questions):
                answers[question] = st.text_input(question, key=f"clarify_{st.session_state.clarify_round}_{i}")
            resume_submitted = st.form_submit_button("Submit answers")
        if resume_submitted:
            with st.spinner("Thinking…"):
                result = _invoke_or_show_quota_error(lambda: graph.invoke(Command(resume=answers), _run_config()))
            _handle_result(result)
            st.rerun()

    if st.session_state.final_state is not None:
        _render_brief_section(st.session_state.final_state)


if __name__ == "__main__":
    main()
