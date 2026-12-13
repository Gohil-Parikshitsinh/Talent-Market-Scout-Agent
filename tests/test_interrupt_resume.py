"""Interrupt/resume (docs/DESIGN.md §2 non-negotiable: pause via `interrupt()`,
resume with `Command(resume=...)`, on the same `thread_id`, via `MemorySaver`).

These tests build the real compiled graph (`build_graph()`) and drive it
through `.invoke()` exactly like `cli.py` does, confirming:
  - a vague request actually pauses (returns `__interrupt__`, doesn't run to
    completion in one call),
  - resuming on the *same* thread_id picks the paused run back up (not a
    fresh run from START) and the Q&A lands in `qa_log`,
  - a clear request never pauses at all,
  - two vague answers in a row apply a default (not a third clarify round)
    and the run still completes end-to-end to a `brief`.
"""

import uuid

from langgraph.types import Command

from src.scout.graph import build_graph


def _thread_config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def test_clear_request_never_interrupts():
    graph = build_graph()
    cfg = _thread_config(str(uuid.uuid4()))
    result = graph.invoke({"raw_input": "Data Analyst, Bangalore"}, cfg)
    assert "__interrupt__" not in result
    assert result["clarify_rounds"] == 0
    assert result["qa_log"] == []
    assert result["brief"] is not None


def test_vague_request_interrupts_at_clarify_with_questions():
    graph = build_graph()
    cfg = _thread_config(str(uuid.uuid4()))
    result = graph.invoke({"raw_input": "Engineer, Texas"}, cfg)
    assert "__interrupt__" in result
    interrupt_obj = result["__interrupt__"][0]
    questions = interrupt_obj.value["questions"]
    assert 1 <= len(questions) <= 3
    assert all(isinstance(q, str) and q for q in questions)


def test_resume_on_same_thread_id_continues_the_paused_run_and_logs_qa():
    """The key HITL assertion: resuming must not restart from `intake` (that
    would re-run assess_clarity fresh and re-interrupt forever, or silently
    diverge) — it must pick back up exactly at `clarify`, merge the answer,
    and record it in `qa_log`."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    cfg = _thread_config(thread_id)

    paused = graph.invoke({"raw_input": "Engineer, Texas"}, cfg)
    assert "__interrupt__" in paused
    questions = paused["__interrupt__"][0].value["questions"]

    answers = {q: "Software Engineer" for q in questions}
    resumed = graph.invoke(Command(resume=answers), cfg)

    # Whatever the resumed run does next (clarify again, or proceed), the
    # answer given must have been recorded against the *same* run's qa_log —
    # proof this was a resume, not a fresh invoke that lost the paused state.
    assert len(resumed["qa_log"]) >= len(questions)
    recorded_answers = {qa.answer for qa in resumed["qa_log"]}
    assert "Software Engineer" in recorded_answers
    assert resumed["clarify_rounds"] == 1


def test_two_vague_answer_rounds_apply_default_and_run_completes():
    """docs/DESIGN.md's documented behaviour: "double-vague -> assumption". Two
    rounds of non-answers must not trigger a third clarify interrupt -
    `apply_clarify_default` kicks in and the run proceeds all the way to a
    `brief`, with the default logged in `assumptions`."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    cfg = _thread_config(thread_id)

    result = graph.invoke({"raw_input": "Engineer, Texas"}, cfg)
    rounds = 0
    while "__interrupt__" in result:
        questions = result["__interrupt__"][0].value["questions"]
        rounds += 1
        result = graph.invoke(Command(resume={q: "not sure" for q in questions}), cfg)

    # Never a third clarify round (MAX_CLARIFY_ROUNDS == 2).
    assert rounds <= 2
    assert result["clarify_rounds"] <= 2
    assert "__interrupt__" not in result
    # The default-application note must be logged, not silent.
    assert any("proceeding with" in a or "Clarification exhausted" in a for a in result["assumptions"])
    # The run must still reach a brief, not dead-end once clarification gives up.
    assert result["brief"] is not None
