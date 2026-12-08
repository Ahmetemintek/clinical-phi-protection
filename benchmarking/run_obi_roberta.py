"""Run OBI DeID RoBERTa over the full ASQ-PHI dataset and save its predictions.

Usage (from the project root):
    python -m benchmarking.run_obi_roberta

Writes to results/obi_roberta/ the same files as run_presidio:
  - predictions.jsonl: one line per query, in dataset order (no gold annotations)
  - summary.json:      prediction counts and latency (no gold-based metrics)
  - samples.json:      up to 5 example predictions per original model label

The model is loaded once, on CPU, before inference and is not included in latency.
Before inference every query is checked against the model's maximum input
length; if any query is too long the run stops. Queries are never truncated.
"""

from __future__ import annotations

from pathlib import Path

from benchmarking.data.loader import DatasetRecord, load_dataset
from benchmarking.detectors.clinical_transformer import ObiRobertaDetector
from benchmarking.run_presidio import (
    check_output,
    run_inference,
    select_samples,
    summarize,
    write_json,
    write_jsonl,
)

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / "obi_roberta"


def check_query_lengths(records: list[DatasetRecord], detector) -> None:
    """Raise ValueError listing every query longer than the detector's `max_length` tokens."""
    too_long = []
    for record in records:
        n_tokens = detector.token_count(record.text)
        if n_tokens > detector.max_length:
            too_long.append((record.query_id, n_tokens))
    if too_long:
        details = ", ".join(f"query_id={qid} ({n} tokens)" for qid, n in too_long)
        raise ValueError(f"{len(too_long)} queries exceed the model's maximum input length of "
                         f"{detector.max_length} tokens: {details}")


def main(output_dir: Path = OUTPUT_DIR) -> dict:
    records = load_dataset()
    print(f"Loaded {len(records)} records")
    detector = ObiRobertaDetector()
    check_query_lengths(records, detector)
    print(f"All queries fit within {detector.max_length} tokens")

    rows = run_inference(records, detector)
    check_output(records, rows)
    summary = summarize(rows)
    summary["detector"] = detector.name

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "predictions.jsonl", rows)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "samples.json", select_samples(rows))
    print(f"Wrote predictions, summary and samples to {output_dir}")
    return summary


if __name__ == "__main__":
    main()
