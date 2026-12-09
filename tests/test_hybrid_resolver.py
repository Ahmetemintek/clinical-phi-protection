import copy

import pytest

from benchmarking.hybrid.resolver import resolve
from benchmarking.hybrid.strategies import DETECTOR_PRIORITY, overlap_clusters, simple_union

Q = "Anna S. seen at Methodist Hospital on April 12, 2023. Call 555-1234."


def P(text, original, std, score, source, start=None):
    if start is None:
        start = Q.index(text)
    return {"text": text, "original_label": original, "standardized_label": std,
            "start": start, "end": start + len(text), "score": score, "source": source}


def presidio(*args, **kwargs):
    return P(*args, source="presidio", **kwargs)


def obi(*args, **kwargs):
    return P(*args, source="obi_roberta_word_level", **kwargs)


def keys(entities):
    return [(e["text"], e["standardized_label"], e["conflict"]) for e in entities]


def test_unknown_strategy_fails_loudly():
    with pytest.raises(ValueError, match="unknown strategy"):
        resolve(Q, [], [], "not_a_strategy")


def test_exact_duplicate_is_merged_in_simple_union_and_keeps_both_sources():
    a = presidio("April 12, 2023", "DATE_TIME", "DATE", 0.85)
    b = obi("April 12, 2023", "DATE", "DATE", 0.99)
    entities = resolve(Q, [a], [b], "simple_union")
    assert len(entities) == 1
    e = entities[0]
    assert e["text"] == "April 12, 2023" and e["standardized_label"] == "DATE"
    assert e["sources"] == ["obi_roberta_word_level", "presidio"]
    assert e["source"] == "obi_roberta_word_level+presidio"
    assert e["original_label"] == "DATE+DATE_TIME"
    assert {c["source"] for c in e["contributions"]} == {"presidio", "obi_roberta_word_level"}
    assert e["conflict"] is False


def test_same_span_different_labels_are_kept_in_simple_union():
    a = presidio("987654321", "US_SSN", "SOCIAL_SECURITY_NUMBER", 0.05, start=0)
    b = obi("987654321", "ID", None, 0.99, start=0)
    query = "987654321"
    entities = resolve(query, [a], [b], "simple_union")
    assert len(entities) == 2
    labels = {e["standardized_label"] for e in entities}
    assert labels == {"SOCIAL_SECURITY_NUMBER", None}


def test_simple_union_does_not_merge_adjacent_or_partial_overlaps():
    a = presidio("Anna S.", "PERSON", "NAME", 0.85)
    b = obi("Anna S", "PATIENT", "NAME", 0.99)
    entities = resolve(Q, [a], [b], "simple_union")
    assert keys(entities) == [("Anna S", "NAME", False), ("Anna S.", "NAME", False)]


def test_inputs_are_not_mutated():
    a = presidio("Anna S.", "PERSON", "NAME", 0.85)
    b = obi("Anna S", "PATIENT", "NAME", 0.99)
    before_a, before_b = copy.deepcopy(a), copy.deepcopy(b)
    for strategy in ("simple_union", "overlap_based", "detector_priority", "confidence_based"):
        resolve(Q, [a], [b], strategy)
        assert a == before_a and b == before_b


def test_partial_overlap_and_nested_spans_are_merged_only_by_overlap_based():
    outer = presidio("Methodist Hospital", "LOCATION", "GEOGRAPHIC_LOCATION", 0.85)
    inner = obi("Hospital", "HOSP", "GEOGRAPHIC_LOCATION", 0.99)
    union = resolve(Q, [outer], [inner], "simple_union")
    merged = resolve(Q, [outer], [inner], "overlap_based")
    assert len(union) == 2
    assert len(merged) == 1
    assert merged[0]["text"] == "Methodist Hospital"
    assert merged[0]["standardized_label"] == "GEOGRAPHIC_LOCATION"
    assert merged[0]["start"] == outer["start"] and merged[0]["end"] == outer["end"]


def test_overlap_based_records_label_conflict_instead_of_picking_a_winner():
    name = presidio("Anna S.", "PERSON", "NAME", 0.85)
    date = obi("S.", "DATE", "DATE", 0.99, start=Q.index("S."))
    entities = resolve(Q, [name], [date], "overlap_based")
    assert len(entities) == 1
    e = entities[0]
    assert e["text"] == "Anna S."
    assert e["standardized_label"] is None
    assert e["original_label"] == "CONFLICT"
    assert e["conflict"] is True
    assert e["conflict_labels"] == ["DATE", "NAME"]


def test_overlap_based_over_merges_a_chain_of_overlaps():
    query = "abcdefghij"
    a = presidio("abcd", "PERSON", "NAME", 0.5, start=0)
    b = obi("cdef", "PATIENT", "NAME", 0.5, start=2)
    c = presidio("efgh", "PERSON", "NAME", 0.5, start=4)
    entities = resolve(query, [a, c], [b], "overlap_based")
    assert len(entities) == 1
    assert entities[0]["text"] == "abcdefgh"
    assert entities[0]["standardized_label"] == "NAME"


def test_adjacent_spans_are_not_merged_by_any_strategy():
    left = presidio("April 12", "DATE_TIME", "DATE", 0.85)
    right = obi(", 2023", "DATE", "DATE", 0.99)
    assert left["end"] == right["start"]
    for strategy in ("simple_union", "overlap_based", "detector_priority", "confidence_based"):
        entities = resolve(Q, [left], [right], strategy)
        assert [e["text"] for e in entities] == ["April 12", ", 2023"], strategy


def test_non_overlapping_predictions_are_all_kept():
    name = presidio("Anna S.", "PERSON", "NAME", 0.85)
    loc = obi("Methodist Hospital", "HOSP", "GEOGRAPHIC_LOCATION", 0.99)
    for strategy in ("simple_union", "overlap_based", "detector_priority", "confidence_based"):
        entities = resolve(Q, [name], [loc], strategy)
        assert {(e["text"], e["standardized_label"]) for e in entities} == {
            ("Anna S.", "NAME"), ("Methodist Hospital", "GEOGRAPHIC_LOCATION")}


def test_detector_priority_prefers_configured_detector_on_same_label_overlap():
    assert DETECTOR_PRIORITY["NAME"] == "presidio"
    a = presidio("Anna S.", "PERSON", "NAME", 0.85)
    b = obi("Anna S", "PATIENT", "NAME", 0.99)
    entities = resolve(Q, [a], [b], "detector_priority")
    assert keys(entities) == [("Anna S.", "NAME", False)]
    assert entities[0]["score"] == 0.85
    assert {c["source"] for c in entities[0]["contributions"]} == {"presidio", "obi_roberta_word_level"}


def test_detector_priority_keeps_the_other_detector_when_preferred_is_absent():
    only_obi = obi("Anna S", "PATIENT", "NAME", 0.99)
    entities = resolve(Q, [], [only_obi], "detector_priority")
    assert keys(entities) == [("Anna S", "NAME", False)]


def test_detector_priority_keeps_unprioritised_categories():
    ssn = presidio("555-1234", "US_SSN", "SOCIAL_SECURITY_NUMBER", 0.05, start=Q.index("555-1234"))
    entities = resolve(Q, [ssn], [], "detector_priority")
    assert keys(entities) == [("555-1234", "SOCIAL_SECURITY_NUMBER", False)]


def test_detector_priority_marks_different_label_overlaps_as_conflicts_and_keeps_both():
    name = presidio("Anna S.", "PERSON", "NAME", 0.85)
    date = obi("April 12, 2023", "DATE", "DATE", 0.99)
    # Force overlap: reuse the name span for the date prediction.
    date = dict(date, start=name["start"], end=name["start"] + 4, text=Q[name["start"]:name["start"] + 4])
    entities = resolve(Q, [name], [date], "detector_priority")
    assert sorted(keys(entities)) == sorted([("Anna", "DATE", True), ("Anna S.", "NAME", True)])
    assert all(e["conflict_labels"] == ["DATE", "NAME"] for e in entities)


def test_confidence_based_prefers_higher_score():
    low = presidio("Anna S.", "PERSON", "NAME", 0.4)
    high = obi("Anna S", "PATIENT", "NAME", 0.9)
    entities = resolve(Q, [low], [high], "confidence_based")
    assert keys(entities) == [("Anna S", "NAME", False)]
    assert entities[0]["score"] == 0.9
    assert any(c["source"] == "presidio" for c in entities[0]["contributions"])


def test_confidence_based_tie_prefers_mapped_then_longer_span_then_earlier_start():
    query = "abcdef"
    mapped = presidio("abcd", "PERSON", "NAME", 0.5, start=0)
    unmapped = obi("abcd", "ID", None, 0.5, start=0)
    entities = resolve(query, [mapped], [unmapped], "confidence_based")
    assert keys(entities) == [("abcd", "NAME", False)]
    assert any(c["standardized_label"] is None for c in entities[0]["contributions"])

    longer = presidio("abcd", "PERSON", "NAME", 0.5, start=0)
    shorter = obi("abc", "PATIENT", "NAME", 0.5, start=0)
    entities = resolve(query, [longer], [shorter], "confidence_based")
    assert keys(entities) == [("abcd", "NAME", False)]

    early = presidio("abc", "PERSON", "NAME", 0.5, start=0)
    late = obi("cde", "PATIENT", "NAME", 0.5, start=2)
    # same score, same mapped, same length: earlier start wins
    entities = resolve(query, [early], [late], "confidence_based")
    assert keys(entities) == [("abc", "NAME", False)]


def test_resolved_text_equals_query_slice_for_every_strategy():
    a = presidio("Anna S.", "PERSON", "NAME", 0.85)
    b = obi("Anna S", "PATIENT", "NAME", 0.99)
    c = presidio("Methodist Hospital", "LOCATION", "GEOGRAPHIC_LOCATION", 0.8)
    d = obi("Hospital", "HOSP", "GEOGRAPHIC_LOCATION", 0.7)
    for strategy in ("simple_union", "overlap_based", "detector_priority", "confidence_based"):
        for e in resolve(Q, [a, c], [b, d], strategy):
            assert Q[e["start"]:e["end"]] == e["text"]
            assert type(e["start"]) is int and type(e["end"]) is int


def test_outputs_are_deterministic():
    a = presidio("Anna S.", "PERSON", "NAME", 0.85)
    b = obi("Anna S", "PATIENT", "NAME", 0.99)
    c = obi("April 12, 2023", "DATE", "DATE", 0.95)
    for strategy in ("simple_union", "overlap_based", "detector_priority", "confidence_based"):
        first = resolve(Q, [a], [b, c], strategy)
        second = resolve(Q, [a], [b, c], strategy)
        assert first == second


def test_overlap_clusters_ignore_adjacency():
    left = presidio("April 12", "DATE_TIME", "DATE", 0.85)
    right = obi(", 2023", "DATE", "DATE", 0.99)
    clusters = overlap_clusters([left, right])
    assert len(clusters) == 2


def test_simple_union_collapses_unmapped_duplicates_at_the_same_span():
    query = "987654321"
    bank = presidio("987654321", "US_BANK_NUMBER", None, 0.05, start=0)
    itin = presidio("987654321", "US_ITIN", None, 0.3, start=0)
    ident = obi("987654321", "ID", None, 0.99, start=0)
    entities = simple_union(query, [bank, itin], [ident])
    assert len(entities) == 1
    assert entities[0]["standardized_label"] is None
    assert len(entities[0]["contributions"]) == 3
