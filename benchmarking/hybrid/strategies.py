"""Four experimental hybrid reconciliation strategies.

Terms (used by every strategy):
  exact duplicate: identical start, end and standardised label (None equals None)
  overlap:         two half-open spans share at least one character
  adjacency:       one span's end equals the other's start; never merged here

Inputs are the saved Presidio and OBI word-level prediction dicts. They are not
modified. Resolved entities keep the original predictions under `contributions`.

Presidio and OBI scores are not calibrated against each other; confidence_based
treats them as comparable numbers only as an experiment.
"""

from __future__ import annotations

from collections import defaultdict

from benchmarking.evaluation.metrics import spans_overlap

DETECTOR_PRIORITY = {
    "NAME": "presidio",
    "PHONE_NUMBER": "presidio",
    "EMAIL_ADDRESS": "presidio",
    "DATE": "obi_roberta_word_level",
    "GEOGRAPHIC_LOCATION": "obi_roberta_word_level",
}

CONTRIBUTION_FIELDS = ("text", "original_label", "standardized_label", "start", "end", "score", "source")


def freeze(prediction: dict) -> dict:
    """Copy the detector-output fields used in reconciliation."""
    missing = [k for k in CONTRIBUTION_FIELDS if k not in prediction]
    if missing:
        raise ValueError(f"prediction is missing field(s) {missing}")
    return {k: prediction[k] for k in CONTRIBUTION_FIELDS}


def overlap_clusters(predictions: list[dict]) -> list[list[dict]]:
    """Partition `predictions` into connected components under span overlap.

    Adjacent spans are not clustered. Empty input yields no clusters. Cluster
    members, and the clusters themselves, are ordered deterministically.
    """
    n = len(predictions)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        a = predictions[i]
        for j in range(i + 1, n):
            b = predictions[j]
            if spans_overlap(a["start"], a["end"], b["start"], b["end"]):
                pi, pj = find(i), find(j)
                if pi != pj:
                    parent[pj] = pi

    groups: dict[int, list[dict]] = defaultdict(list)
    for i, pred in enumerate(predictions):
        groups[find(i)].append(pred)

    clusters = [sorted(members, key=_pred_sort_key) for members in groups.values()]
    clusters.sort(key=lambda c: _pred_sort_key(c[0]))
    return clusters


def _pred_sort_key(p: dict) -> tuple:
    return (p["start"], p["end"], p["source"], p["original_label"], p["text"])


def _entity_sort_key(e: dict) -> tuple:
    return (e["start"], e["end"], e["source"], e["original_label"], e["text"])


def _mapped_labels(predictions: list[dict]) -> list[str]:
    return sorted({p["standardized_label"] for p in predictions if p["standardized_label"] is not None})


def _join_original_labels(contributions: list[dict]) -> str:
    labels = sorted({c["original_label"] for c in contributions})
    return "+".join(labels)


def _max_score(contributions: list[dict]):
    scores = [c["score"] for c in contributions if c["score"] is not None]
    return max(scores) if scores else None


def make_entity(query: str, start: int, end: int, contributions: list[dict], *,
                standardized_label: str | None, original_label: str,
                conflict: bool = False, conflict_labels: list[str] | None = None,
                score=None) -> dict:
    """Build a resolved entity whose text is `query[start:end]`."""
    if type(start) is not int or type(end) is not int:
        raise ValueError(f"start/end must be integers, got {start!r}, {end!r}")
    if not 0 <= start < end <= len(query):
        raise ValueError(f"invalid offsets [{start}, {end}) for text of length {len(query)}")
    if not contributions:
        raise ValueError("resolved entity has no contributions")
    text = query[start:end]
    if not text:
        raise ValueError(f"empty span [{start}, {end})")
    sources = sorted({c["source"] for c in contributions})
    labels = list(conflict_labels) if conflict_labels is not None else _mapped_labels(contributions)
    return {
        "text": text,
        "start": start,
        "end": end,
        "standardized_label": standardized_label,
        "original_label": original_label,
        "score": _max_score(contributions) if score is None else score,
        "source": "+".join(sources),
        "sources": sources,
        "conflict": conflict,
        "conflict_labels": labels if conflict else [],
        "contributions": [freeze(c) for c in contributions],
    }


def simple_union(query: str, presidio: list[dict], obi: list[dict]) -> list[dict]:
    """Keep every prediction; merge only exact (start, end, standardised label) duplicates."""
    groups: dict[tuple, list[dict]] = {}
    order: list[tuple] = []
    for pred in presidio + obi:
        key = (pred["start"], pred["end"], pred["standardized_label"])
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(pred)

    entities = []
    for key in order:
        members = groups[key]
        start, end, label = key
        entities.append(make_entity(
            query, start, end, members,
            standardized_label=label,
            original_label=_join_original_labels(members),
            conflict=False,
        ))
    return sorted(entities, key=_entity_sort_key)


def overlap_based(query: str, presidio: list[dict], obi: list[dict]) -> list[dict]:
    """Merge each overlap cluster to [min start, max end). Adjacent spans stay separate.

    If every mapped contributing label agrees, that label is used. If two or more
    mapped labels appear, standardised_label is None and conflict is True. A cluster
    of only unmapped predictions stays unmapped. This will over-merge distinct
    entities that happen to overlap.
    """
    entities = []
    for cluster in overlap_clusters(presidio + obi):
        start = min(p["start"] for p in cluster)
        end = max(p["end"] for p in cluster)
        mapped = _mapped_labels(cluster)
        if len(mapped) > 1:
            entities.append(make_entity(
                query, start, end, cluster,
                standardized_label=None, original_label="CONFLICT",
                conflict=True, conflict_labels=mapped,
            ))
        elif len(mapped) == 1:
            entities.append(make_entity(
                query, start, end, cluster,
                standardized_label=mapped[0], original_label=_join_original_labels(cluster),
            ))
        else:
            entities.append(make_entity(
                query, start, end, cluster,
                standardized_label=None, original_label=_join_original_labels(cluster),
            ))
    return sorted(entities, key=_entity_sort_key)


def detector_priority(query: str, presidio: list[dict], obi: list[dict]) -> list[dict]:
    """Keep original spans; on same-label overlap prefer DETECTOR_PRIORITY.

    Categories not in DETECTOR_PRIORITY are left unchanged (no invented preference).
    Different-label overlaps keep every selected span and mark each as a conflict.
    Adjacent spans are not merged.
    """
    entities = []
    for cluster in overlap_clusters(presidio + obi):
        by_label: dict = defaultdict(list)
        for pred in cluster:
            by_label[pred["standardized_label"]].append(pred)

        selected: list[tuple[dict, list[dict]]] = []
        for label, group in by_label.items():
            if label in DETECTOR_PRIORITY:
                preferred = [p for p in group if p["source"] == DETECTOR_PRIORITY[label]]
                winners = preferred or list(group)
            else:
                winners = list(group)
            winner_ids = {id(w) for w in winners}
            losers = [p for p in group if id(p) not in winner_ids]
            for winner in winners:
                contrib = [winner] + [p for p in losers
                                      if spans_overlap(winner["start"], winner["end"], p["start"], p["end"])]
                selected.append((winner, contrib))

        remaining_mapped = _mapped_labels([w for w, _ in selected])
        conflict = len(remaining_mapped) > 1
        extra_conflict = []
        if conflict:
            extra_conflict = [p for p in cluster if p["standardized_label"] is not None]

        for winner, contrib in selected:
            provenance = list(contrib)
            if conflict:
                seen = {(c["source"], c["start"], c["end"], c["original_label"]) for c in provenance}
                for other in extra_conflict:
                    key = (other["source"], other["start"], other["end"], other["original_label"])
                    if key not in seen:
                        provenance.append(other)
                        seen.add(key)
            entities.append(make_entity(
                query, winner["start"], winner["end"], provenance,
                standardized_label=winner["standardized_label"],
                original_label=winner["original_label"],
                conflict=conflict, conflict_labels=remaining_mapped,
                score=winner["score"],
            ))
    return sorted(entities, key=_entity_sort_key)


def _confidence_sort_key(p: dict) -> tuple:
    """Better predictions sort first. Scores are not comparable across detectors."""
    score = p["score"] if p["score"] is not None else float("-inf")
    mapped = 0 if p["standardized_label"] is not None else 1
    return (-score, mapped, -(p["end"] - p["start"]), p["start"], p["source"], p["original_label"], p["text"])


def confidence_based(query: str, presidio: list[dict], obi: list[dict]) -> list[dict]:
    """Greedy non-maximum suppression by score; overlapping losers are dropped.

    Tie-break, in order: mapped over unmapped, longer span, earlier start,
    source name ascending, original_label ascending, text ascending.
    Adjacent spans are not merged. No score threshold is applied.
    """
    ranked = sorted(presidio + obi, key=_confidence_sort_key)
    winners: list[dict] = []
    suppressed: dict[int, list[dict]] = defaultdict(list)
    for pred in ranked:
        overlapping = [w for w in winners if spans_overlap(pred["start"], pred["end"], w["start"], w["end"])]
        if overlapping:
            for winner in overlapping:
                suppressed[id(winner)].append(pred)
            continue
        winners.append(pred)

    entities = []
    for winner in winners:
        contrib = [winner] + suppressed[id(winner)]
        mapped = _mapped_labels(contrib)
        conflict = len(mapped) > 1
        entities.append(make_entity(
            query, winner["start"], winner["end"], contrib,
            standardized_label=winner["standardized_label"],
            original_label=winner["original_label"],
            conflict=conflict, conflict_labels=mapped,
            score=winner["score"],
        ))
    return sorted(entities, key=_entity_sort_key)


STRATEGIES = {
    "simple_union": simple_union,
    "overlap_based": overlap_based,
    "detector_priority": detector_priority,
    "confidence_based": confidence_based,
}
