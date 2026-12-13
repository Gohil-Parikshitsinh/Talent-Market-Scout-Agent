"""Shared pytest fixtures: network is blocked everywhere, always.

docs/DESIGN.md §11: tests must never be able to reach the real Gemini or Adzuna
APIs, even if SCOUT_MODE is accidentally exported as "live" in the shell that
runs pytest, or a future node forgets to route through the mock. This file is
intentionally minimal — test suite (Phase 5) builds further fixtures on top of
it (e.g. loading tests/fixtures/adzuna/*.json, scripting TOOL_SCRIPT).
"""

import os

import httpx
import pytest

# Set *before* `config` (or anything that imports it) is ever imported, so
# `config.py`'s own module-level `SCOUT_MODE = os.getenv("SCOUT_MODE", "mock")`
# reads "mock" on its first (and only - modules are cached) import this test
# session, regardless of what a developer's local `.env` has left set for a
# manual live-testing session. `load_dotenv()` never overrides an
# already-set env var (its default `override=False`), so this wins even
# though `.env` is loaded after this line runs. This also means every other
# module's own `from ..config import SCOUT_MODE`-style copy (e.g.
# `nodes/fetch.py`) is correct from the start, not just `config.SCOUT_MODE`
# itself - something a fixture-time monkeypatch alone couldn't fix, since
# those copies are bound once at import time, not looked up dynamically.
os.environ["SCOUT_MODE"] = "mock"

from src.scout import config as scout_config  # noqa: E402  (must follow the env override above)


class BlockedNetworkError(RuntimeError):
    """Raised instead of making a real HTTP call during tests.

    Seeing this means some code path tried to reach the network. Either the
    test should run with SCOUT_MODE=mock (the default) and use the fixture
    data in tests/fixtures/, or the specific call needs to be mocked.
    """


def _blocked_send(self, request, **kwargs):
    raise BlockedNetworkError(f"Blocked real network call to {request.url}")


async def _blocked_async_send(self, request, **kwargs):
    raise BlockedNetworkError(f"Blocked real network call to {request.url}")


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    """Autouse: every test gets httpx's actual network path replaced with a
    loud failure, regardless of whether it goes through httpx.get/post or a
    raw httpx.Client()/httpx.AsyncClient() instance (both route through
    `.send` internally)."""
    monkeypatch.setattr(httpx.Client, "send", _blocked_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", _blocked_async_send)


@pytest.fixture(autouse=True)
def force_mock_mode(monkeypatch):
    """Force SCOUT_MODE=mock for every test, no matter what — belt-and-braces
    on top of the module-level `os.environ` override above, so a test can
    never accidentally observe/reach "live" mode even if some future code
    path re-reads the env var or `config.SCOUT_MODE` dynamically. docs/DESIGN.md
    §11: tests must never be able to exercise the real Gemini/Adzuna path."""
    monkeypatch.setenv("SCOUT_MODE", "mock")
    monkeypatch.setattr(scout_config, "SCOUT_MODE", "mock")


@pytest.fixture(autouse=True)
def isolated_adzuna_cache(tmp_path, monkeypatch):
    """Redirect the on-disk Adzuna response cache (tools.py's
    `_ADZUNA_CACHE_DIR`) to a fresh temp directory per test. Without this, a
    test that exercises `_fetch_page_live` directly (e.g. test_api_errors.py's
    retry tests) could read a stale cache file left by a developer's earlier
    real live run with matching query params - silently skipping the retry
    path the test means to exercise - and would otherwise write real files
    into the repo's own `.cache/` directory on every test run."""
    from src.scout import tools as scout_tools

    monkeypatch.setattr(scout_tools, "_ADZUNA_CACHE_DIR", tmp_path / "adzuna_cache")
