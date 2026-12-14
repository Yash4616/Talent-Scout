"""Reading a sample of a large market in depth (ANALYSIS_SAMPLE_SIZE): the slow step on the free
LLM tiers is reading postings, so above the sample size a reproducible random sample is read."""

from __future__ import annotations

from talent_scout.graph.nodes.analysis import sample_postings
from tests.fakes import make_postings


def test_sample_has_the_requested_size_and_keeps_the_input_order():
    postings = make_postings(300)
    got = sample_postings(postings, 120)
    assert len(got) == 120
    order = {p.id: i for i, p in enumerate(postings)}
    assert [order[p.id] for p in got] == sorted(order[p.id] for p in got)


def test_sample_is_the_same_on_a_rerun_whatever_the_input_order():
    postings = make_postings(300)
    first = {p.id for p in sample_postings(postings, 120)}
    again = {p.id for p in sample_postings(list(reversed(postings)), 120)}
    assert first == again  # same postings, same sample: their cached readings are reused


def test_sample_is_not_the_newest_or_the_first_postings():
    postings = make_postings(300)  # newest first, as prepare_analysis orders them
    ids = {p.id for p in sample_postings(postings, 120)}
    head = {p.id for p in postings[:120]}
    tail = {p.id for p in postings[180:]}
    assert ids != head
    assert ids & tail  # older postings are drawn too


def test_a_market_under_the_sample_size_is_read_whole():
    postings = make_postings(40)
    assert sample_postings(postings, 120) == postings
