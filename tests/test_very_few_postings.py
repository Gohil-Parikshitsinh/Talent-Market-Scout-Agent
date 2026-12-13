"""Edge case: a niche role that Adzuna barely has anything for (the
`niche_small_town` mock fixture, 3 results, never matches any of the real
`_MOCK_ROUTES` so it's hit via the sparse fallback — see tools.py).

docs/DESIGN.md requirements this exercises: broaden+refetch *at most* twice, then
continue anyway and say so; confidence computed in code must come out "Low"
below CONFIDENCE_MEDIUM_MIN; the "why" must land in both `assumptions` and
`brief.run_notes` (docs/DESIGN.md §2's "graceful handling... very few postings").
"""

import uuid

from src.scout import config
from src.scout.graph import build_graph
from src.scout.schemas import confidence_for


def test_niche_role_broadens_twice_then_proceeds_with_low_confidence():
    graph = build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}

    # "USA" resolves country unambiguously (and isn't itself a region in
    # AMBIGUOUS_LOCATIONS when part of a longer "City, State, USA" string) so
    # this request is clear and never pauses at clarify — isolating this test
    # to the fetch-volume behaviour only.
    result = graph.invoke({"raw_input": "Welding Inspector, Loveland, Colorado, USA"}, cfg)

    assert "__interrupt__" not in result

    # Exactly MAX_FETCH_RETRIES broaden attempts happened (route_volume's cap),
    # not more: fetch_attempts counts the initial pass too, so this is
    # MAX_FETCH_RETRIES + 1 total collect_and_dedupe passes.
    assert result["fetch_attempts"] == config.MAX_FETCH_RETRIES + 1

    # Still thin even after broadening — the niche fixture only ever has 3.
    assert len(result["postings"]) < config.MIN_POSTINGS
    assert result["stats"].n_relevant < config.CONFIDENCE_MEDIUM_MIN

    # Confidence for every insight must be "Low" (code-computed, never the
    # LLM's own guess) given so few postings.
    brief = result["brief"]
    assert brief is not None
    for insight in brief.insights:
        if insight.dimension in ("demand", "skills"):
            assert insight.confidence == confidence_for(insight.n_postings) == "Low"

    # The broaden decisions (and the final "giving up" note) must be logged,
    # both in state.assumptions and surfaced into the brief's run_notes.
    assert any("broaden" in a.lower() for a in result["assumptions"])
    assert any(
        "continuing with the data collected so far" in a for a in result["assumptions"]
    )
    assert any(
        "continuing with the data collected so far" in a for a in brief.run_notes.assumptions
    )
