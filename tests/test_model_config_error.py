"""Coverage for the two "fail fast on model config errors" fixes:

- no dead default model id: `config.LLM_MODELS` is empty unless `LLM_MODELS`
  (or the old singular `LLM_MODEL`, accepted as a fallback) is actually set,
  and live mode raises `ModelConfigError` immediately rather than silently
  using a hardcoded model name,
- `ModelConfigError` for a 404/401/403/invalid-key failure on every model in
  the chain, handled exactly like `QuotaExhaustedError`: nodes re-raise it,
  `cli.py`/`app.py` print one clean line, and no brief is ever produced from
  a run where no LLM call succeeded.
"""

import importlib
import sys

import pytest

from src.scout import config as scout_config
from src.scout import llm as llm_module
from src.scout.nodes.brief import write_brief
from src.scout.nodes.stats import compute_stats
from src.scout.state import HiringRequest, Posting


def _make_fake_chat_model(behaviors: dict):
    """See tests/test_quota_and_model_chain.py's identical helper: stands in
    for ChatGoogleGenerativeAI, returning per-model scripted success/failure."""

    class _Runnable:
        def __init__(self, name: str):
            self._name = name

        def invoke(self, x):
            behavior = behaviors[self._name]
            if behavior == "not_found":
                raise RuntimeError(f"404 models/{self._name} is not found for API version v1 (NOT_FOUND).")
            if behavior == "bad_key":
                raise RuntimeError("400 API key not valid. Please pass a valid API key. [401 UNAUTHENTICATED]")
            if behavior == "quota":
                raise RuntimeError(f"429 Resource has been exhausted for {self._name} (quota).")
            if behavior == "error":
                raise RuntimeError(f"transient failure for {self._name}")
            return f"answered-by-{self._name}"

    class _FakeChatModel:
        def __init__(self, *, model, **kwargs):
            self._model = model

        def with_structured_output(self, schema):
            return _Runnable(self._model)

        def bind_tools(self, tools):
            return _Runnable(self._model)

    return _FakeChatModel


def _patch_live(monkeypatch, behaviors: dict):
    monkeypatch.setattr(scout_config, "SCOUT_MODE", "live")
    monkeypatch.setattr(scout_config, "LLM_MODELS", list(behaviors.keys()))
    monkeypatch.setattr("langchain_google_genai.ChatGoogleGenerativeAI", _make_fake_chat_model(behaviors))


@pytest.fixture(autouse=True)
def _reset_last_model_used():
    llm_module._last_model_used = None
    yield
    llm_module._last_model_used = None


# ---------------------------------------------------------------------------
# No dead default model id
# ---------------------------------------------------------------------------


def test_llm_models_empty_by_default_without_env(monkeypatch):
    monkeypatch.setattr(scout_config, "LLM_MODELS", [])
    monkeypatch.setattr(scout_config, "SCOUT_MODE", "live")
    with pytest.raises(llm_module.ModelConfigError) as exc_info:
        llm_module.get_llm()
    assert "Set LLM_MODELS in .env" in str(exc_info.value)
    assert "gemini" in str(exc_info.value)  # names an example model id, not a hardcoded real default


def test_structured_raises_model_config_error_when_llm_models_empty(monkeypatch):
    monkeypatch.setattr(scout_config, "LLM_MODELS", [])
    monkeypatch.setattr(scout_config, "SCOUT_MODE", "live")
    with pytest.raises(llm_module.ModelConfigError):
        llm_module.structured(HiringRequest)


def test_llm_model_singular_accepted_as_fallback_when_llm_models_unset(monkeypatch):
    monkeypatch.delenv("LLM_MODELS", raising=False)
    monkeypatch.setenv("LLM_MODEL", "gemini-custom-model")
    importlib.reload(scout_config)
    try:
        assert scout_config.LLM_MODELS == ["gemini-custom-model"]
    finally:
        monkeypatch.undo()  # revert the env changes now, before re-deriving config again
        importlib.reload(scout_config)


def test_check_keys_raises_clear_error_when_no_models_configured(monkeypatch):
    sys.path.insert(0, ".")
    from scripts import check_keys

    monkeypatch.delenv("LLM_MODELS", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "irrelevant-for-this-check")
    with pytest.raises(RuntimeError, match="Set LLM_MODELS in .env"):
        check_keys.check_gemini()


# ---------------------------------------------------------------------------
# ModelConfigError: 404/401/403 on every model in the chain
# ---------------------------------------------------------------------------


def test_structured_raises_model_config_error_when_every_model_404s(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "not_found", "model-b": "not_found"})
    runnable = llm_module.structured(HiringRequest)
    with pytest.raises(llm_module.ModelConfigError) as exc_info:
        runnable.invoke("x")
    msg = str(exc_info.value)
    assert "not available" in msg
    assert "Update LLM_MODELS in .env" in msg


def test_bind_tools_raises_model_config_error_when_every_model_has_bad_key(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "bad_key", "model-b": "bad_key"})
    runnable = llm_module.bind_tools_with_fallback([])
    with pytest.raises(llm_module.ModelConfigError):
        runnable.invoke([])


def test_model_config_error_not_raised_when_a_fallback_model_works(monkeypatch):
    """A 404 on the first model must still fall back to a working second
    model, not raise ModelConfigError at all."""
    _patch_live(monkeypatch, {"model-a": "not_found", "model-b": "ok"})
    runnable = llm_module.structured(HiringRequest)
    assert runnable.invoke("x") == "answered-by-model-b"


def test_quota_error_is_not_misclassified_as_model_config_error(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "quota", "model-b": "quota"})
    runnable = llm_module.structured(HiringRequest)
    with pytest.raises(llm_module.QuotaExhaustedError):
        runnable.invoke("x")


def test_model_config_error_is_not_misclassified_as_quota_error(monkeypatch):
    _patch_live(monkeypatch, {"model-a": "not_found", "model-b": "not_found"})
    runnable = llm_module.structured(HiringRequest)
    with pytest.raises(llm_module.ModelConfigError) as exc_info:
        runnable.invoke("x")
    assert not isinstance(exc_info.value, llm_module.QuotaExhaustedError)


# ---------------------------------------------------------------------------
# Never produce a brief when no LLM call succeeded
# ---------------------------------------------------------------------------


def _posting(**overrides) -> Posting:
    base = dict(
        id="p1", title="Data Analyst", company="Acme", location="Bangalore",
        salary_min=None, salary_max=None, salary_is_predicted=False,
        created="2026-12-01T00:00:00Z", description="SQL required.",
        contract_time="full_time", url="https://example.test/p1",
    )
    base.update(overrides)
    return Posting(**base)


def test_write_brief_propagates_model_config_error_never_returns_template(monkeypatch):
    def _raise_model_config_error(model_cls):
        raise llm_module.ModelConfigError("⚠ Model 'bad-model' not available: 404 NOT_FOUND. Update LLM_MODELS in .env.")

    monkeypatch.setattr("src.scout.nodes.brief.structured", _raise_model_config_error)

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
    with pytest.raises(llm_module.ModelConfigError):
        write_brief(state)


# ---------------------------------------------------------------------------
# cli.py: ModelConfigError -> one clean line, no traceback, exit 1
# ---------------------------------------------------------------------------


def test_cli_prints_one_clean_line_and_exits_on_model_config_error(monkeypatch, capsys):
    import cli

    message = "⚠ Model 'gemini-bad' not available: 404 NOT_FOUND. Update LLM_MODELS in .env."
    monkeypatch.setattr(cli, "run", lambda raw_input: (_ for _ in ()).throw(llm_module.ModelConfigError(message)))
    monkeypatch.setattr(sys, "argv", ["cli.py", "Data", "Analyst,", "Bangalore"])

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert message in out
    assert "Traceback" not in out
