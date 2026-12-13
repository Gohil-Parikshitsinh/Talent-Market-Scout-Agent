"""Export the compiled graph's structure (CLAUDE.md §6 Phase 6 extra).

Writes `docs/graph.mmd` (Mermaid text, always) and tries for `docs/graph.png`
too, but only via a *single*, short-timeout attempt at LangChain's built-in
`draw_mermaid_png()` — which calls out to the public mermaid.ink renderer.
This environment's network is an allowlist that does not include mermaid.ink,
so that call is expected to fail (fast, thanks to its own 10s request
timeout, and `max_retries=0` here so it doesn't even retry once); when it
does, this script logs why and leaves `docs/graph.mmd` as the deliverable.
A human with network access to mermaid.ink (or a local mermaid-cli/graphviz
install) can regenerate the PNG later with the exact same `.mmd` text.

Run with:  python scripts/export_graph.py
"""

import logging
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    # Mirrors pytest.ini's `pythonpath = .`: this script lives in scripts/,
    # not the repo root, so `src` isn't importable unless we add the repo
    # root ourselves (python only auto-adds *this file's* directory).
    sys.path.insert(0, str(_REPO_ROOT))

from src.scout.graph import build_graph

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    graph = build_graph().get_graph()

    mermaid_text = graph.draw_mermaid()
    mmd_path = OUT_DIR / "graph.mmd"
    mmd_path.write_text(mermaid_text)
    logger.info("Wrote %s (%d bytes)", mmd_path, len(mermaid_text))

    try:
        png_bytes = graph.draw_mermaid_png(max_retries=0)
    except Exception as exc:  # noqa: BLE001 - deliberately broad, see module docstring
        logger.info(
            "Skipping docs/graph.png: mermaid.ink isn't reachable from this environment (%s: %s). "
            "docs/graph.mmd is the diagram; render it with any Mermaid-capable "
            "viewer, or re-run this script somewhere with network access to "
            "mermaid.ink / a local mermaid-cli install.",
            type(exc).__name__,
            exc,
        )
        return

    png_path = OUT_DIR / "graph.png"
    png_path.write_bytes(png_bytes)
    logger.info("Wrote %s (%d bytes)", png_path, len(png_bytes))


if __name__ == "__main__":
    main()
