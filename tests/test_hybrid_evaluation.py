import json

from benchmarking import evaluate_hybrid as hy
from benchmarking import run_hybrid as run
from benchmarking.data.loader import DatasetRecord, GoldEntity
from benchmarking.detectors.label_mapping import DETECTOR_LABEL_MAPPINGS
from benchmarking.evaluate_presidio import evaluate as evaluate_predictions

PRESIDIO = DETECTOR_LABEL_MAPPINGS["presidio"]
OBI = DETECTOR_LABEL_MAPPINGS["obi_roberta"]
Q = "Patient Anna S. seen at Methodist Hospital on April 12, 2023."
NEG = "What is the dose of metformin in Boston?"


def gold(query, text, label):
    start = query.index(text)
    return GoldEntity(text, label, start, start + len(text), "matched")


def pred(query, text, original, mapping, source, start=None):
    if start is None:
        start = query.index(text)
    return {"text": text, "original_label": original, "standardized_label": mapping.get(original),
            "start": start, "end": start + len(text), "score": 0.9, "source": source}


def resolved(query, text, original, std, source="presidio", conflict=False):
    start = query.index(text)
    entity = pred(query, text, original, {original: std}, source)
    entity.update({
        "sources": [source], "conflict": conflict, "conflict_labels": [],
        "contributions": [dict(entity)],
    })
    return entity


def test_evaluate_reuses_strict_matching_and_sets_hybrid_detector_name():
    records = [
        DatasetRecord(0, Q, True, [gold(Q, "Anna S.", "NAME"), gold(Q, "April 12, 2023", "DATE")]),
        DatasetRecord(1, NEG, False, []),
        DatasetRecord(2, "Seen at UCSF.", True, [GoldEntity("UCSF", "GEOGRAPHIC_LOCATION", None, None, "ambiguous")]),
    ]
    rows = [
        {"query_id": 0, "text": Q, "has_phi": True, "latency_ms": 1.0,
         "predictions": [resolved(Q, "Anna S.", "PERSON", "NAME"), resolved(Q, "April 12, 2023", "DATE", "DATE")]},
        {"query_id": 1, "text": NEG, "has_phi": False, "latency_ms": 1.0,
         "predictions": [resolved(NEG, "Boston", "LOCATION", "GEOGRAPHIC_LOCATION")]},
        {"query_id": 2, "text": "Seen at UCSF.", "has_phi": True, "latency_ms": 1.0,
         "predictions": [resolved("Seen at UCSF.", "UCSF", "LOCATION", "GEOGRAPHIC_LOCATION")]},
    ]
    evaluation, fps, fns = hy.evaluate(records, rows, "hybrid_simple_union")
    baseline, _, _ = evaluate_predictions(records, rows)
    assert evaluation["detector"] == "hybrid_simple_union"
    for key in ("counts", "overall", "per_category", "unmapped_predictions", "hard_negatives", "errors"):
        assert evaluation[key] == baseline[key]
    assert evaluation["counts"]["excluded_query_ids"] == [2]
    assert evaluation["overall"]["tp"] == 2
    assert evaluation["hard_negatives"]["mapped_predictions_counted_as_fp"] == 1
    assert evaluation["overall"]["fp"] == 1
    assert fps[0]["text"] == "Boston" and fns == []


def test_conflict_entities_are_unmapped():
    records = [DatasetRecord(0, Q, True, [gold(Q, "Anna S.", "NAME")])]
    conflict = resolved(Q, "Anna S.", "CONFLICT", None)
    rows = [{"query_id": 0, "text": Q, "has_phi": True, "latency_ms": 1.0, "predictions": [conflict]}]
    evaluation, fps, fns = hy.evaluate(records, rows, "hybrid_overlap_based")
    assert evaluation["overall"] == {"tp": 0, "fp": 0, "fn": 1, "precision": None, "recall": 0.0, "f1": 0.0}
    assert evaluation["counts"]["unmapped_predictions"] == 1
    assert fps == [] and fns[0]["text"] == "Anna S."


def test_run_hybrid_writes_four_strategy_outputs_from_saved_predictions(tmp_path, monkeypatch):
    records = [
        DatasetRecord(0, Q, True, []),
        DatasetRecord(1, NEG, False, []),
    ]
    presidio_rows = [
        {"query_id": 0, "text": Q, "has_phi": True, "latency_ms": 1.0,
         "predictions": [pred(Q, "Anna S.", "PERSON", PRESIDIO, "presidio"),
                         pred(Q, "April 12, 2023", "DATE_TIME", PRESIDIO, "presidio")]},
        {"query_id": 1, "text": NEG, "has_phi": False, "latency_ms": 1.0,
         "predictions": [pred(NEG, "Boston", "LOCATION", PRESIDIO, "presidio")]},
    ]
    obi_rows = [
        {"query_id": 0, "text": Q, "has_phi": True, "latency_ms": 1.0,
         "predictions": [pred(Q, "Anna S", "PATIENT", OBI, "obi_roberta_word_level"),
                         pred(Q, "April 12, 2023", "DATE", OBI, "obi_roberta_word_level")]},
        {"query_id": 1, "text": NEG, "has_phi": False, "latency_ms": 1.0, "predictions": []},
    ]
    presidio_path = tmp_path / "presidio.jsonl"
    obi_path = tmp_path / "obi.jsonl"
    presidio_path.write_text("".join(json.dumps(r) + "\n" for r in presidio_rows), encoding="utf-8")
    obi_path.write_text("".join(json.dumps(r) + "\n" for r in obi_rows), encoding="utf-8")
    out = tmp_path / "hybrid"
    monkeypatch.setattr(run, "load_dataset", lambda: records)

    summaries = run.main(output_dir=out, presidio_path=presidio_path, obi_path=obi_path)

    inputs = [json.loads(line) for line in (out / "inputs.jsonl").read_text().splitlines()]
    assert [row["query_id"] for row in inputs] == [0, 1]
    assert summaries.keys() == {"simple_union", "overlap_based", "detector_priority", "confidence_based"}
    for strategy in summaries:
        rows = [json.loads(line) for line in (out / strategy / "predictions.jsonl").read_text().splitlines()]
        assert [row["query_id"] for row in rows] == [0, 1]
        assert rows[0]["text"] == Q
        for row in rows:
            for p in row["predictions"]:
                assert row["text"][p["start"]:p["end"]] == p["text"]
        summary = json.loads((out / strategy / "summary.json").read_text())
        assert summary["predictions"]["total"] == sum(len(row["predictions"]) for row in rows)
        assert summary["hybrid"]["input_presidio_predictions"] == 3
        assert summary["hybrid"]["input_obi_predictions"] == 2

    union = [json.loads(line) for line in (out / "simple_union" / "predictions.jsonl").read_text().splitlines()]
    # Anna S. and Anna S are not exact duplicates; April 12, 2023 is.
    texts = [p["text"] for p in union[0]["predictions"]]
    assert texts.count("April 12, 2023") == 1
    assert "Anna S." in texts and "Anna S" in texts


def test_evaluate_hybrid_main_writes_outputs_without_touching_predictions(tmp_path, monkeypatch):
    records = [DatasetRecord(0, Q, True, [gold(Q, "Anna S.", "NAME")])]
    entity = resolved(Q, "Anna S.", "PERSON", "NAME")
    row = {"query_id": 0, "text": Q, "has_phi": True, "latency_ms": 1.0, "predictions": [entity]}
    summary = {"hybrid": {"strategy": "simple_union", "input_presidio_predictions": 1,
                          "input_obi_predictions": 1, "entities_with_multiple_sources": 0,
                          "entities_with_conflict": 0, "conflict_label_pairs": {}}}
    for strategy in hy.STRATEGIES:
        d = tmp_path / strategy
        d.mkdir()
        (d / "predictions.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (d / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    before = (tmp_path / "simple_union" / "predictions.jsonl").read_bytes()
    monkeypatch.setattr(hy, "load_dataset", lambda: records)
    monkeypatch.setattr(hy, "BASELINES", {
        "presidio": tmp_path / "b_presidio.json",
        "obi_pipeline": tmp_path / "b_pipe.json",
        "obi_word_level": tmp_path / "b_wl.json",
    })
    stub = {
        "overall": {"tp": 0, "fp": 0, "fn": 1, "precision": None, "recall": 0.0, "f1": 0.0},
        "counts": {"mapped_predictions": 0, "unmapped_predictions": 0},
        "hard_negatives": {"mapped_predictions_counted_as_fp": 0},
        "per_category": {"NAME": {"tp": 0, "fp": 0, "fn": 1, "precision": None, "recall": 0.0, "f1": 0.0}},
    }
    for name in ("b_presidio.json", "b_pipe.json", "b_wl.json"):
        (tmp_path / name).write_text(json.dumps(stub), encoding="utf-8")

    evaluations = hy.main(results_dir=tmp_path)

    assert (tmp_path / "simple_union" / "predictions.jsonl").read_bytes() == before
    assert evaluations["simple_union"]["overall"]["tp"] == 1
    report = (tmp_path / "comparison_report.md").read_text(encoding="utf-8")
    assert report.startswith("# Hybrid PHI detection: comparison on ASQ-PHI")
    assert "| simple_union |" in report
    assert (tmp_path / "simple_union" / "evaluation_report.md").read_text().startswith(
        "# Hybrid evaluation on ASQ-PHI")
