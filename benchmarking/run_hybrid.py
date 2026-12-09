"""Reconcile saved Presidio and OBI word-level predictions with four hybrid strategies.

Usage (from the project root):
    python -m benchmarking.run_hybrid

Reads, and does not modify:
  - data/processed/asq_phi_processed.jsonl
  - results/presidio/predictions.jsonl
  - results/obi_roberta_word_level/predictions.jsonl

Writes to results/hybrid/:
  - inputs.jsonl: the paired detector predictions used by every strategy
  - simple_union/, overlap_based/, detector_priority/, confidence_based/:
      predictions.jsonl and summary.json

No detector is run. Reconciliation latency is timed per query and excludes
the original Presidio and OBI inference.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from benchmarking.data.loader import DatasetRecord, load_dataset
from benchmarking.detectors.label_mapping import DETECTOR_LABEL_MAPPINGS
from benchmarking.hybrid.resolver import resolve
from benchmarking.hybrid.strategies import STRATEGIES
from benchmarking.run_presidio import check_output, count_sorted, summarize, write_json, write_jsonl

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "hybrid"
PRESIDIO_PREDICTIONS = Path(__file__).resolve().parents[1] / "results" / "presidio" / "predictions.jsonl"
OBI_PREDICTIONS = Path(__file__).resolve().parents[1] / "results" / "obi_roberta_word_level" / "predictions.jsonl"
PREDICTION_FIELDS = ("text", "original_label", "standardized_label", "start", "end", "score", "source")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_detector_rows(path: Path, records: list[DatasetRecord], expected_source: str,
                       mapping: dict[str, str]) -> list[dict]:
    """Load a saved detector file and check it matches `records` in dataset order."""
    rows = load_jsonl(path)
    if len(rows) != len(records):
        raise ValueError(f"{path.name}: {len(rows)} rows but the dataset has {len(records)} records")
    for row, record in zip(rows, records):
        where = f"{path.name} (query_id={row.get('query_id')!r})"
        if row.get("query_id") != record.query_id:
            raise ValueError(f"{where}: expected query_id {record.query_id} (rows must follow dataset order)")
        if row.get("text") != record.text:
            raise ValueError(f"{where}: query text differs from the dataset")
        if row.get("has_phi") != record.has_phi:
            raise ValueError(f"{where}: has_phi differs from the dataset")
        if not isinstance(row.get("predictions"), list):
            raise ValueError(f"{where}: 'predictions' must be a list")
        for i, p in enumerate(row["predictions"]):
            where_p = f"{where}, prediction {i}"
            missing = [k for k in PREDICTION_FIELDS if k not in p]
            if missing:
                raise ValueError(f"{where_p}: missing field(s) {missing}")
            start, end = p["start"], p["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(record.text):
                raise ValueError(f"{where_p}: invalid offsets [{start!r}, {end!r})")
            if record.text[start:end] != p["text"]:
                raise ValueError(f"{where_p}: text {p['text']!r} does not match query[{start}:{end}]")
            if p["source"] != expected_source:
                raise ValueError(f"{where_p}: source {p['source']!r} is not {expected_source!r}")
            if p["standardized_label"] != mapping.get(p["original_label"]):
                raise ValueError(
                    f"{where_p}: standardized_label {p['standardized_label']!r} for {p['original_label']!r} "
                    f"does not match the current mapping")
    return rows


def pair_inputs(records: list[DatasetRecord], presidio_rows: list[dict], obi_rows: list[dict]) -> list[dict]:
    """One paired input record per dataset row, in dataset order."""
    paired = []
    for record, presidio, obi in zip(records, presidio_rows, obi_rows):
        if presidio["query_id"] != obi["query_id"] or presidio["text"] != obi["text"]:
            raise ValueError(f"Presidio and OBI rows disagree at query_id={record.query_id}")
        paired.append({
            "query_id": record.query_id,
            "text": record.text,
            "has_phi": record.has_phi,
            "presidio": presidio["predictions"],
            "obi_roberta_word_level": obi["predictions"],
        })
    return paired


def hybrid_stats(rows: list[dict], n_presidio: int, n_obi: int, strategy: str) -> dict:
    entities = [p for row in rows for p in row["predictions"]]
    n_conflict = sum(1 for e in entities if e["conflict"])
    n_multi = sum(1 for e in entities if len(e["sources"]) > 1)
    by_conflict = Counter(label for e in entities if e["conflict"] for label in e["conflict_labels"])
    return {
        "strategy": strategy,
        "input_presidio_predictions": n_presidio,
        "input_obi_predictions": n_obi,
        "entities_with_multiple_sources": n_multi,
        "entities_with_conflict": n_conflict,
        "conflict_label_pairs": count_sorted(Counter(
            "+".join(e["conflict_labels"]) for e in entities if e["conflict"] and e["conflict_labels"])),
        "conflict_labels": count_sorted(by_conflict),
        "latency_ms_scope": "per query: reconciliation only; excludes Presidio and OBI inference",
    }


def resolve_all(paired: list[dict], strategy: str) -> list[dict]:
    rows = []
    for item in paired:
        start = time.perf_counter()
        entities = resolve(item["text"], item["presidio"], item["obi_roberta_word_level"], strategy)
        latency_ms = (time.perf_counter() - start) * 1000.0
        rows.append({
            "query_id": item["query_id"],
            "text": item["text"],
            "has_phi": item["has_phi"],
            "latency_ms": latency_ms,
            "predictions": entities,
        })
    return rows


def main(output_dir: Path = OUTPUT_DIR,
         presidio_path: Path = PRESIDIO_PREDICTIONS,
         obi_path: Path = OBI_PREDICTIONS) -> dict:
    records = load_dataset()
    print(f"Loaded {len(records)} records")
    presidio_rows = load_detector_rows(
        presidio_path, records, "presidio", DETECTOR_LABEL_MAPPINGS["presidio"])
    obi_rows = load_detector_rows(
        obi_path, records, "obi_roberta_word_level", DETECTOR_LABEL_MAPPINGS["obi_roberta"])
    paired = pair_inputs(records, presidio_rows, obi_rows)
    n_presidio = sum(len(item["presidio"]) for item in paired)
    n_obi = sum(len(item["obi_roberta_word_level"]) for item in paired)
    print(f"Paired {n_presidio} Presidio and {n_obi} OBI word-level predictions")

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "inputs.jsonl", paired)

    summaries = {}
    for strategy in STRATEGIES:
        rows = resolve_all(paired, strategy)
        check_output(records, rows)
        summary = summarize(rows)
        summary["detector"] = f"hybrid_{strategy}"
        summary["hybrid"] = hybrid_stats(rows, n_presidio, n_obi, strategy)

        strategy_dir = output_dir / strategy
        strategy_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(strategy_dir / "predictions.jsonl", rows)
        write_json(strategy_dir / "summary.json", summary)
        summaries[strategy] = summary
        print(f"{strategy}: {summary['predictions']['total']} entities "
              f"({summary['hybrid']['entities_with_conflict']} conflicts) -> {strategy_dir}")
    return summaries


if __name__ == "__main__":
    main()
