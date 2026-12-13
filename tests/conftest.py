"""Shared pytest fixtures: network is blocked everywhere, always.

docs/DESIGN.md §11: tests must never be able to reach the real Gemini or Adzuna
APIs, even if SCOUT_MODE is accidentally exported as "live" in the shell that
runs pytest, or a future node forgets to route through the mock. This file is
intentionally minimal — test suite (Phase 5) builds further fixtures on top of
it (e.g. loading tests/fixtures/adzuna/*.json, scripting TOOL_SCRIPT).
"""

import httpx
import pytest

from src.scout import config as scout_config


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


@pytest.fixture(autouse=True, scope="session")
def require_mock_mode():
    """Hard stop if the test session isn't running in mock mode at all —
    config.SCOUT_MODE is read once at import time, so this can't be fixed by
    monkeypatching the environment mid-test; it must be mock before pytest
    even starts (it is, by default: docs/DESIGN.md §11)."""
    assert scout_config.SCOUT_MODE == "mock", (
        "Tests must run with SCOUT_MODE=mock (the default). Refusing to run "
        f"with SCOUT_MODE={scout_config.SCOUT_MODE!r}."
    )
