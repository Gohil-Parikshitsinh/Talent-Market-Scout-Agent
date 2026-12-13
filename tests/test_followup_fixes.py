"""Coverage for the remaining follow-up fixes:

- skill extraction only ever extracts skills required of the CANDIDATE, not
  words describing the company/product/culture (e.g. "AI-driven company"
  must not yield "Artificial Intelligence"), and scans the job title too,
- `cli.py` saves a postings.json diagnostic dump (id/title/company/
  description) and logs a skill-mention sanity-check line,
- `RunNotes.model_used` says exactly "template (no LLM)" when the template
  brief was used, never a stale model name from an earlier node's call.
"""

import json
import logging

from src.scout.nodes.analyse import _log_skill_sanity_check, analyse_batch
from src.scout.nodes.brief import write_brief
from src.scout.nodes.stats import compute_stats
from src.scout.normalise import extract_keyword_skills
from src.scout.state import HiringRequest, Posting

import cli


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


# ---------------------------------------------------------------------------
# Candidate-only skill extraction
# ---------------------------------------------------------------------------


def test_extract_keyword_skills_ignores_ai_driven_company_descriptor():
    found = extract_keyword_skills("Join our AI-driven company building the future of retail.")
    assert "ai" not in found


def test_extract_keyword_skills_still_finds_ai_as_a_genuine_requirement():
    found = extract_keyword_skills("Requirements: 3+ years experience with AI and machine learning.")
    assert "ai" in found


def test_extract_keyword_skills_ignores_aws_powered_descriptor():
    found = extract_keyword_skills("Our AWS-powered infrastructure scales automatically.")
    assert "aws" not in found


def test_extract_keyword_skills_scans_title_as_well_as_description():
    found = extract_keyword_skills("Power BI Developer Looking for a strong analytical mindset.")
    assert "power bi" in found


def test_analyse_batch_merges_keyword_pass_without_company_descriptor_false_positive(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.analyse.structured", lambda model_cls: None)
    batch = [
        {
            "id": "p1",
            "title": "Data Analyst",
            "description": "We are an AI-driven company. Requires SQL and Excel.",
        }
    ]
    out = analyse_batch({"batch": batch, "role": "Data Analyst"})
    skills = {s for item in out["batch_results"][0].items for s in item.skills}
    assert "ai" not in skills
    assert any("sql" in s.lower() for s in skills)


# ---------------------------------------------------------------------------
# SQL/Excel skill sanity-check diagnostic log line
# ---------------------------------------------------------------------------


def test_log_skill_sanity_check_counts_descriptions_mentioning_sql_and_excel(caplog):
    postings = [
        _posting(id="p1", description="Needs strong SQL skills."),
        _posting(id="p2", description="Excel and SQL required."),
        _posting(id="p3", description="No relevant tools mentioned here."),
    ]
    with caplog.at_level(logging.INFO, logger="src.scout.nodes.analyse"):
        _log_skill_sanity_check(postings)
    assert any("2 of 3 descriptions mention SQL, 1 mention Excel" in r.message for r in caplog.records)


def test_log_skill_sanity_check_does_not_false_positive_on_excellent():
    """'excellent' must not count as a mention of 'Excel' - word-boundary
    matching, not a bare substring check."""
    from src.scout.nodes.analyse import _EXCEL_RE

    assert _EXCEL_RE.search("We offer an excellent work environment.") is None


# ---------------------------------------------------------------------------
# cli.py: postings.json diagnostic dump
# ---------------------------------------------------------------------------


def test_save_postings_dump_writes_only_id_title_company_description(tmp_path):
    postings = [
        _posting(id="p1", title="Data Analyst", company="Acme", description="SQL required."),
        _posting(id="p2", title="Senior Data Analyst", company="Globex", description="Excel required."),
    ]
    cli._save_postings_dump(postings, tmp_path)
    dumped = json.loads((tmp_path / "postings.json").read_text(encoding="utf-8"))
    assert dumped == [
        {"id": "p1", "title": "Data Analyst", "company": "Acme", "description": "SQL required."},
        {"id": "p2", "title": "Senior Data Analyst", "company": "Globex", "description": "Excel required."},
    ]


# ---------------------------------------------------------------------------
# model_used == "template (no LLM)" exactly when the template brief is used
# ---------------------------------------------------------------------------


def _brief_state() -> dict:
    state = {
        "request": HiringRequest(role="Data Analyst", location="Bangalore", country="in", currency="INR"),
        "postings": [_posting(id=f"p{i}") for i in range(10)],
        "qa_log": [],
        "fetch_attempts": 0,
        "assumptions": [],
        "api_errors": [],
        "skills": [],
    }
    state.update(compute_stats(state))
    return state


def test_model_used_says_template_when_structured_llm_unavailable(monkeypatch):
    monkeypatch.setattr("src.scout.nodes.brief.structured", lambda model_cls: None)
    out = write_brief(_brief_state())
    assert out["brief"].run_notes.model_used == "template (no LLM)"


def test_model_used_says_template_when_validation_fails_twice(monkeypatch):
    from src.scout.schemas import BriefNarrative, NarrativeInsight

    bad_narrative = BriefNarrative(
        summary="50 relevant postings were found (n=50).",
        insights=[
            NarrativeInsight(dimension="demand", text="999999999 relevant postings (n=999999999)."),
            NarrativeInsight(dimension="compensation", text="Pay unclear (n=1)."),
            NarrativeInsight(dimension="skills", text="SQL is common (n=1)."),
            NarrativeInsight(dimension="demand", text="More postings (n=10)."),
        ],
        outlook_level="Competitive",
        outlook_reason="n_relevant is moderate.",
        recommended_title="Data Analyst",
    )

    class _FixedRunnable:
        def invoke(self, *a, **kw):
            return bad_narrative

    monkeypatch.setattr("src.scout.nodes.brief.structured", lambda model_cls: _FixedRunnable())
    out = write_brief(_brief_state())
    assert out["brief"].run_notes.model_used == "template (no LLM)"


def test_model_used_is_real_model_name_on_llm_success(monkeypatch):
    from src.scout import llm as llm_module

    llm_module._record_model_used("gemini-2.0-flash")
    try:
        out = write_brief(_brief_state())
        assert out["brief"].run_notes.model_used == "gemini-2.0-flash"
    finally:
        llm_module._last_model_used = None


# ---------------------------------------------------------------------------
# Quiet third-party logs
# ---------------------------------------------------------------------------


def test_cli_quiets_noisy_third_party_loggers():
    """Importing cli.py (already done at module import time above) must
    raise httpx/httpcore/google_genai/google to WARNING, so their own
    INFO-level chatter ("HTTP Request: ...", "AFC is enabled...") never
    prints during a normal run."""
    for name in ("httpx", "httpcore", "google_genai", "google"):
        assert logging.getLogger(name).level == logging.WARNING
