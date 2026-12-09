import json

import pytest

from benchmarking import evaluate_obi_roberta
from benchmarking.data.loader import DatasetRecord, GoldEntity, load_dataset
from benchmarking.detectors.label_mapping import DETECTOR_LABEL_MAPPINGS
from benchmarking.evaluate_obi_roberta import evaluate, load_predictions

OBI_MAPPING = DETECTOR_LABEL_MAPPINGS["obi_roberta"]
Q = "Patient Anna S., 34, seen by Dr. Lee at Methodist Hospital in Boston on April 12, 2023 (MRN 998877)."


def gold(query, text, label):
    start = query.index(text)
    return GoldEntity(text, label, start, start + len(text), "matched")


def pred(query, text, original_label, score=0.9, start=None):
    """A saved OBI prediction; standardized_label comes from the real obi_roberta mapping."""
    if start is None:
        start = query.index(text)
    return {"text": text, "original_label": original_label, "standardized_label": OBI_MAPPING.get(original_label),
            "start": start, "end": start + len(text), "score": score, "source": "obi_roberta"}


def make(query_id, query, gold_entities, predictions, has_phi=None):
    if has_phi is None:
        has_phi = bool(gold_entities)
    record = DatasetRecord(query_id=query_id, text=query, has_phi=has_phi, entities=gold_entities)
    row = {"query_id": query_id, "text": query, "has_phi": has_phi, "latency_ms": 1.0,
           "predictions": predictions}
    return record, row


def run(*pairs):
    return evaluate([r for r, _ in pairs], [row for _, row in pairs])


def test_exact_one_to_one_matching_with_duplicates_and_split_entities():
    evaluation, fps, fns = run(make(0, Q, [gold(Q, "Anna S.", "NAME"), gold(Q, "April 12, 2023", "DATE")], [
        pred(Q, "Anna S.", "PATIENT"),
        pred(Q, "Anna S.", "PATIENT", score=0.5),  # duplicate: kept, extra one is an FP
        pred(Q, "April 12,", "DATE"),              # split entity: fragments do not match gold
        pred(Q, "2023", "DATE"),
    ]))
    o = evaluation["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (1, 3, 1)
    assert evaluation["errors"]["fp_by_gold_relation"] == {
        "overlapping_gold_different_span": 2, "duplicate_of_matched_prediction": 1}
    assert evaluation["errors"]["fn_by_prediction_relation"] == {"overlapping_prediction_different_span": 1}
    assert [f["text"] for f in fns] == ["April 12, 2023"]
    assert sorted((f["text"], f["score"]) for f in fps) == [("2023", 0.9), ("Anna S.", 0.5), ("April 12,", 0.9)]
    assert evaluation["detector"] == "obi_roberta"


def test_obi_labels_are_evaluated_through_their_mapping():
    evaluation, _, _ = run(make(0, Q, [
        gold(Q, "Anna S.", "NAME"), gold(Q, "Lee", "NAME"),
        gold(Q, "Methodist Hospital", "GEOGRAPHIC_LOCATION"), gold(Q, "Boston", "GEOGRAPHIC_LOCATION"),
        gold(Q, "April 12, 2023", "DATE"),
    ], [
        pred(Q, "Anna S.", "PATIENT"), pred(Q, "Lee", "STAFF"),
        pred(Q, "Methodist Hospital", "HOSP"), pred(Q, "Boston", "LOC"),
        pred(Q, "April 12, 2023", "DATE"),
    ]))
    pc = evaluation["per_category"]
    assert (pc["NAME"]["tp"], pc["GEOGRAPHIC_LOCATION"]["tp"], pc["DATE"]["tp"]) == (2, 2, 1)
    assert evaluation["overall"]["fp"] == evaluation["overall"]["fn"] == 0
    assert evaluation["counts"]["mapped_predictions"] == 5


def test_unmapped_predictions_excluded_from_metrics_but_reported():
    evaluation, fps, fns = run(make(0, Q, [gold(Q, "998877", "MEDICAL_RECORD_NUMBER")], [
        pred(Q, "998877", "ID"),
        pred(Q, "34", "AGE"),
    ]))
    o = evaluation["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (0, 0, 1)
    assert fps == []
    assert (evaluation["counts"]["mapped_predictions"], evaluation["counts"]["unmapped_predictions"]) == (0, 2)
    u = evaluation["unmapped_predictions"]
    assert u["by_original_label"] == {"AGE": 1, "ID": 1}
    assert u["exact_gold_span_by_label"] == {"ID -> MEDICAL_RECORD_NUMBER": 1}
    assert evaluation["errors"]["fn_by_prediction_relation"] == {"same_span_unmapped_only": 1}
    assert fns[0]["overlapping_predictions"][0]["original_label"] == "ID"


def test_hard_negative_mapped_predictions_are_false_positives():
    neg = "Guidelines for a 55-year-old male diagnosed in 2021 in Boston?"
    evaluation, fps, _ = run(
        make(0, neg, [], [pred(neg, "55", "AGE"), pred(neg, "2021", "DATE"), pred(neg, "Boston", "LOC")]),
        make(1, "No identifiers here.", [], []),
    )
    h = evaluation["hard_negatives"]
    assert (h["records"], h["records_with_predictions"], h["predictions"]) == (2, 1, 3)
    assert h["mapped_predictions_counted_as_fp"] == 2
    assert h["by_category"] == {"DATE": 1, "GEOGRAPHIC_LOCATION": 1, "UNMAPPED": 1}
    assert h["by_original_label"] == {"AGE": 1, "DATE": 1, "LOC": 1}
    assert evaluation["overall"]["fp"] == 2
    assert evaluation["errors"]["fp_by_original_label"] == {"DATE": 1, "LOC": 1}
    assert all(f["has_phi"] is False and f["overlapping_gold"] == [] for f in fps)


def test_records_with_unresolved_gold_are_excluded():
    unresolved_q = "Seen at UCSF and UCSF again by Dr Lee."
    unresolved = make(1, unresolved_q,
                      [GoldEntity("UCSF", "GEOGRAPHIC_LOCATION", None, None, "ambiguous"),
                       gold(unresolved_q, "Lee", "NAME")],
                      [pred(unresolved_q, "Lee", "STAFF"), pred(unresolved_q, "UCSF", "HOSP")])
    evaluation, fps, fns = run(make(0, Q, [gold(Q, "Anna S.", "NAME")], []), unresolved)
    c = evaluation["counts"]
    assert (c["eligible_records"], c["excluded_records"], c["excluded_query_ids"]) == (1, 1, [1])
    assert (c["excluded_gold_annotations"], c["excluded_unresolved_gold_annotations"]) == (2, 1)
    assert (c["excluded_predictions"], c["eligible_predictions"]) == (2, 0)
    assert all(e["query_id"] == 0 for e in fps + fns)


def test_real_dataset_excludes_the_same_four_records_as_presidio():
    records = load_dataset()
    rows = [{"query_id": r.query_id, "text": r.text, "has_phi": r.has_phi, "latency_ms": 1.0, "predictions": []}
            for r in records]
    c = evaluate(records, rows)[0]["counts"]
    assert c["excluded_query_ids"] == [22, 134, 149, 568]
    assert (c["excluded_gold_annotations"], c["excluded_unresolved_gold_annotations"]) == (16, 4)
    assert (c["eligible_records"], c["eligible_gold_annotations"]) == (1047, 2957)


def test_overall_and_per_category_metrics():
    evaluation, _, _ = run(make(0, Q, [
        gold(Q, "Anna S.", "NAME"),
        gold(Q, "Methodist Hospital", "GEOGRAPHIC_LOCATION"),
        gold(Q, "April 12, 2023", "DATE"),
    ], [
        pred(Q, "Anna S.", "PATIENT"),       # TP NAME
        pred(Q, "Patient", "STAFF"),         # FP NAME
        pred(Q, "Methodist", "HOSP"),        # FP GEOGRAPHIC_LOCATION (split)
        pred(Q, "Hospital", "HOSP"),         # FP GEOGRAPHIC_LOCATION (split); gold is FN
        pred(Q, "April 12, 2023", "DATE"),   # TP DATE
    ]))
    o = evaluation["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (2, 3, 1)
    assert o["precision"] == pytest.approx(0.4)
    assert o["recall"] == pytest.approx(2 / 3)
    assert o["f1"] == pytest.approx(0.5)

    pc = evaluation["per_category"]
    assert pc["NAME"] == {"tp": 1, "fp": 1, "fn": 0, "precision": 0.5, "recall": 1.0, "f1": pytest.approx(2 / 3)}
    assert pc["GEOGRAPHIC_LOCATION"] == {"tp": 0, "fp": 2, "fn": 1, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert pc["DATE"] == {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert pc["FAX_NUMBER"] == {"tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1": None}
    assert len(pc) == 13


# ---- loading and outputs ----

def _write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_load_predictions_validates_against_dataset_and_obi_mapping(tmp_path):
    record, row = make(0, Q, [gold(Q, "Anna S.", "NAME")], [pred(Q, "Anna S.", "PATIENT"), pred(Q, "34", "AGE")])
    other_record, other_row = make(1, "No identifiers here.", [], [])
    path = tmp_path / "predictions.jsonl"

    _write_rows(path, [row, other_row])
    assert load_predictions(path, [record, other_record]) == [row, other_row]

    bad_cases = [
        ([other_row, row], "expected query_id 0"),
        ([{**row, "text": "other"}, other_row], "query text differs"),
        ([{**row, "predictions": [pred(Q, "Anna S.", "PATIENT", start=9)]}, other_row], "does not match"),
        ([{**row, "predictions": [dict(pred(Q, "Anna S.", "PATIENT"), end=999)]}, other_row], "invalid offsets"),
        ([{**row, "predictions": [dict(pred(Q, "34", "AGE"), standardized_label="DATE")]}, other_row],
         "current OBI RoBERTa mapping"),
        ([{**row, "predictions": [dict(pred(Q, "Anna S.", "PATIENT"), original_label="PERSON")]}, other_row],
         "current OBI RoBERTa mapping"),
        ([row], "1 rows but the dataset has 2"),
    ]
    for bad_rows, message in bad_cases:
        _write_rows(path, bad_rows)
        with pytest.raises(ValueError, match=message):
            load_predictions(path, [record, other_record])


def test_main_writes_four_outputs_without_touching_predictions(tmp_path, monkeypatch):
    neg = "What is the dose of metformin in Boston?"
    pairs = [
        make(0, Q, [gold(Q, "Anna S.", "NAME"), gold(Q, "998877", "MEDICAL_RECORD_NUMBER")],
             [pred(Q, "Anna S.", "PATIENT"), pred(Q, "998877", "ID")]),
        make(1, neg, [], [pred(neg, "Boston", "LOC")]),
    ]
    _write_rows(tmp_path / "predictions.jsonl", [row for _, row in pairs])
    before = (tmp_path / "predictions.jsonl").read_bytes()
    monkeypatch.setattr(evaluate_obi_roberta, "load_dataset", lambda: [r for r, _ in pairs])

    evaluation = evaluate_obi_roberta.main(results_dir=tmp_path)

    assert (tmp_path / "predictions.jsonl").read_bytes() == before
    assert json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8")) == evaluation
    assert evaluation["detector"] == "obi_roberta"
    fps = [json.loads(line) for line in (tmp_path / "false_positives.jsonl").read_text().splitlines()]
    fns = [json.loads(line) for line in (tmp_path / "false_negatives.jsonl").read_text().splitlines()]
    assert [(f["query_id"], f["text"], f["original_label"]) for f in fps] == [(1, "Boston", "LOC")]
    assert [(f["query_id"], f["text"], f["label"]) for f in fns] == [(0, "998877", "MEDICAL_RECORD_NUMBER")]

    report = (tmp_path / "evaluation_report.md").read_text(encoding="utf-8")
    assert report.startswith("# OBI RoBERTa evaluation on ASQ-PHI")
    assert "## Methodology" in report and "strict one-to-one exact match" in report
    assert "| NAME | 1 | 1 | 0 | 0 |" in report                     # Support, TP, FP, FN
    assert "| MEDICAL_RECORD_NUMBER | 1 | 0 | 0 | 1 |" in report
    assert "{'ID -> MEDICAL_RECORD_NUMBER': 1}" in report
    assert "Presidio label" not in report
