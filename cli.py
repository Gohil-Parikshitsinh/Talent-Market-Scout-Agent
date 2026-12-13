"""Terminal runner.

    python cli.py "Data Analyst, Bangalore"

Runs the graph on a fresh thread_id; whenever the graph pauses at clarify()
(`__interrupt__` in the result), prints the questions, reads answers from
stdin, and resumes with `Command(resume=answers)` on the *same* thread_id.
Loops until the graph reaches END, then saves whatever it produced to
`runs/<timestamp>/` (a full MarketBrief once Phase 4 is wired in; for now,
the understood request/plan/assumptions).
"""

import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langgraph.types import Command

from src.scout.graph import build_graph
from src.scout.llm import ModelConfigError, QuotaExhaustedError, quota_exhausted_message
from src.scout.render import save_brief
from src.scout.state import Posting

# So the diagnostic lines nodes log at INFO (e.g. analyse.py's skill sanity
# check) actually reach the terminal - without this, Python's logging module
# silently drops anything below WARNING by default.
logging.basicConfig(level=logging.INFO, format="%(message)s")

# These third-party libraries log their own INFO-level chatter ("HTTP
# Request: POST https://...", "AFC is enabled...") that would otherwise
# print on every single live-mode LLM/Adzuna call - noise a normal run has
# no use for. Quieted to WARNING specifically (not the root logger above) so
# this project's own INFO diagnostics still show.
for _noisy_logger in ("httpx", "httpcore", "google_genai", "google"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)


def _ask_questions(questions: list[str]) -> dict:
    print("\nI need a bit more detail before searching:")
    answers: dict[str, str] = {}
    for q in questions:
        answers[q] = input(f"  - {q}\n    > ").strip()
    return answers


def _json_default(obj):
    # Pydantic v2 models (HiringRequest, ClarityCheck, SearchPlan, QA, ...)
    # don't serialise with plain `json.dumps` out of the box.
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return str(obj)


def run(raw_input: str) -> dict:
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    run_config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke({"raw_input": raw_input}, run_config)
    while "__interrupt__" in result:
        interrupt_obj = result["__interrupt__"][0]
        questions = interrupt_obj.value.get("questions", [])
        answers = _ask_questions(questions)
        result = graph.invoke(Command(resume=answers), run_config)

    return result


def _save_postings_dump(postings: list[Posting], out_dir: Path) -> None:
    """Diagnostic dump of the raw postings this run collected (id, title,
    company, description only - no salary/url/etc.) to
    `runs/<timestamp>/postings.json`, so a human can spot-check what the
    skill extraction/stats pipeline actually saw without digging through
    run.json's mixed bag of models."""
    dump = [
        {"id": p.id, "title": p.title, "company": p.company, "description": p.description}
        for p in postings
    ]
    (out_dir / "postings.json").write_text(json.dumps(dump, indent=2), encoding="utf-8")


def save_run(raw_input: str, state: dict) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out_dir = Path("runs") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    brief = state.get("brief")
    payload = {
        "raw_input": raw_input,
        "request": state.get("request"),
        "clarity": state.get("clarity"),
        "qa_log": state.get("qa_log", []),
        "clarify_rounds": state.get("clarify_rounds"),
        "plan": state.get("plan"),
        "assumptions": state.get("assumptions", []),
        "brief": brief,
    }
    (out_dir / "run.json").write_text(
        json.dumps(payload, indent=2, default=_json_default), encoding="utf-8"
    )

    _save_postings_dump(state.get("postings", []), out_dir)

    if brief is not None:
        # Phase 4 (brief): write the authoritative brief.json (via
        # MarketBrief.model_dump_json, not the generic `_json_default` dump
        # above which is only for run.json's mixed bag of models) plus the
        # Markdown rendering, into the same `runs/<timestamp>/` directory.
        save_brief(brief, out_dir)

    return out_dir


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python cli.py "<hiring request, e.g. Data Analyst, Bangalore>"')
        raise SystemExit(1)

    raw_input = " ".join(sys.argv[1:])
    try:
        final_state = run(raw_input)
    except QuotaExhaustedError:
        # Clean one-line exit, no traceback: every model in LLM_MODELS is
        # quota-exhausted, so there's nothing more this run can do.
        print(quota_exhausted_message())
        raise SystemExit(1)
    except ModelConfigError as exc:
        # Clean one-line exit, no traceback: LLM_MODELS is empty, or every
        # configured model is unavailable/misconfigured — the message is
        # already the exact line to show (see llm.py's raise sites).
        print(str(exc))
        raise SystemExit(1)

    print("\n--- Request understood ---")
    print(final_state.get("request"))
    if final_state.get("assumptions"):
        print("\n--- Assumptions ---")
        for a in final_state["assumptions"]:
            print(f"- {a}")

    out_dir = save_run(raw_input, final_state)
    print(f"\nSaved run to {out_dir}")


if __name__ == "__main__":
    main()
