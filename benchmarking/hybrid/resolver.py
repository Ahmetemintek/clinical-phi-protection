"""Apply one hybrid reconciliation strategy to Presidio and OBI word-level predictions.

The original prediction lists are not modified. Every resolved span is checked
against the query: offsets are integers and `text == query[start:end]`.
"""

from __future__ import annotations

from benchmarking.hybrid.strategies import STRATEGIES, freeze, make_entity  # noqa: F401


def resolve(query: str, presidio_preds: list[dict], obi_preds: list[dict], strategy: str) -> list[dict]:
    """Return resolved entities for `strategy` without mutating the inputs."""
    if not isinstance(query, str):
        raise TypeError(f"query must be str, got {type(query).__name__}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")

    presidio = [freeze(p) for p in presidio_preds]
    obi = [freeze(p) for p in obi_preds]
    entities = STRATEGIES[strategy](query, presidio, obi)
    _validate(query, entities)
    return entities


def _validate(query: str, entities: list[dict]) -> None:
    if not isinstance(entities, list):
        raise ValueError(f"strategy must return a list, got {type(entities).__name__}")
    for i, entity in enumerate(entities):
        where = f"resolved entity {i}"
        for key in ("text", "start", "end", "standardized_label", "original_label", "source",
                    "sources", "conflict", "conflict_labels", "contributions"):
            if key not in entity:
                raise ValueError(f"{where}: missing field {key!r}")
        start, end = entity["start"], entity["end"]
        if type(start) is not int or type(end) is not int:
            raise ValueError(f"{where}: start/end must be integers, got {start!r}, {end!r}")
        if not 0 <= start < end <= len(query):
            raise ValueError(f"{where}: invalid offsets [{start}, {end})")
        if query[start:end] != entity["text"]:
            raise ValueError(f"{where}: text {entity['text']!r} does not match query[{start}:{end}]")
        if not entity["contributions"]:
            raise ValueError(f"{where}: contributions must be non-empty")
        if not entity["sources"] or entity["source"] != "+".join(entity["sources"]):
            raise ValueError(f"{where}: source {entity['source']!r} does not match sources {entity['sources']!r}")
