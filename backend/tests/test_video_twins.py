"""Videodaki ayrı eşya kanıtı yalnızca aynı karedeki kutulardan gelir."""

from itertools import permutations

import pytest

from app.models import Relation, Sighting
from app.worker.video import consolidate_video_sightings, video_twins

SHARED = {1: {"mouse", "computer mouse"}, 2: {"mouse"}}


def hit(item, confidence=.8, anchor=1, relation=Relation.on, width=10):
    return Sighting(item_id=item, anchor_id=anchor, relation=relation, confidence=confidence,
                    bbox=[0, 0, width, 10] if width else None, detail={} if width else {"source": "vlm_missing"})


@pytest.mark.parametrize("frames,expected", [
    ([[hit(1, .95)], [hit(2, .4)], [hit(2, .3)]], {1: 2}),
    ([[hit(1)], [hit(2, .9)]], {1: 2}),
    ([[hit(2)], [hit(1)]], {2: 1}),
    ([[hit(1), hit(2, width=5)]], {2: 1}),  # IoU tam 0,50
    ([[hit(1), hit(2, width=6)]], {2: 1}),
    ([[hit(1), hit(2, width=4)]], {}),
    ([[hit(1)], [hit(2)], [hit(1, relation=None), hit(2, width=4)]], {}),
    ([[hit(1), hit(2)], [hit(1), hit(2, width=4)]], {}),
    ([[hit(1)], [hit(2, anchor=2)]], {}),
    ([[hit(1)], [hit(2, relation=Relation.under)]], {}),
    ([[hit(1)], [hit(2, width=0)]], {}),
    ([[hit(1)], [hit(2)], [hit(1, anchor=2)]], {}),  # Çelişki oylamada elendi.
])
def test_twin_rules(frames, expected):
    located = consolidate_video_sightings(frames)
    assert video_twins(located, frames, SHARED, set()) == expected


def test_books_and_different_prompts_survive():
    frames = [[hit(1)], [hit(2)]]
    located = consolidate_video_sightings(frames)
    assert video_twins(located, frames, SHARED, {1}) == {}
    assert video_twins(located, frames, {1: {"computer mouse"}, 2: {"mouse"}}, set()) == {}


def test_three_items_are_independent_of_order_and_dropped_item_cannot_suppress_another():
    frames = [[hit(i)] for i in (3, 2, 1)]
    for order in permutations(consolidate_video_sightings(frames)):
        assert video_twins(list(order), frames, {**SHARED, 3: {"mouse"}}, set()) == {2: 1, 3: 1}
        chain = {1: {"mouse"}, 2: {"mouse", "pointer"}, 3: {"pointer"}}
        assert video_twins(list(order), frames, chain, set()) == {2: 1}
