import json

from benchmarking import evaluate_obi_roberta, evaluate_obi_roberta_word_level as wl_eval
from benchmarking.data.loader import DatasetRecord, GoldEntity
from benchmarking.detectors.label_mapping import DETECTOR_LABEL_MAPPINGS

OBI_MAPPING = DETECTOR_LABEL_MAPPINGS["obi_roberta"]
Q = "Patient Anna S. seen at Methodist Hospital on April 12, 2023 (MRN 998877)."
NEG = "What is the dose of metformin in Boston?"


def gold(query, text, label):
    start = query.index(text)
    return GoldEntity(text, label, start, start + len(text), "matched")


def pred(query, text, original_label):
    start = query.index(text)
    return {"text": text, "original_label": original_label, "standardized_label": OBI_MAPPING.get(original_label),
            "start": start, "end": start + len(text), "score": 0.9, "source": "obi_roberta_word_level"}


def pairs():
    records = [
        DatasetRecord(0, Q, True, [gold(Q, "Anna S.", "NAME"), gold(Q, "Methodist Hospital", "GEOGRAPHIC_LOCATION"),
                                   gold(Q, "April 12, 2023", "DATE"), gold(Q, "998877", "MEDICAL_RECORD_NUMBER")]),
        DatasetRecord(1, NEG, False, []),
        DatasetRecord(2, "Seen at UCSF.", True, [GoldEntity("UCSF", "GEOGRAPHIC_LOCATION", None, None, "ambiguous")]),
    ]
    predictions = [
        [pred(Q, "Anna S", "PATIENT"),              # gold minus trailing period: FP + FN
         pred(Q, "Methodist", "HOSP"), pred(Q, "Hospital", "HOSP"),  # fragments: 2 FP + FN
         pred(Q, "April 12, 2023", "DATE"),         # TP
         pred(Q, "998877", "ID")],                  # unmapped, same span as gold: FN only
        [pred(NEG, "Boston", "LOC")],               # hard negative: FP
        [pred("Seen at UCSF.", "UCSF", "HOSP")],    # excluded record
    ]
    rows = [{"query_id": r.query_id, "text": r.text, "has_phi": r.has_phi, "latency_ms": 1.0, "predictions": p}
            for r, p in zip(records, predictions)]
    return records, rows


def test_uses_the_shared_strict_evaluation_and_own_detector_name():
    records, rows = pairs()
    evaluation, fps, fns = wl_eval.evaluate(records, rows)
    baseline, _, _ = evaluate_obi_roberta.evaluate(records, rows)
    assert evaluation["detector"] == "obi_roberta_word_level"
    for key in ("counts", "overall", "per_category", "unmapped_predictions", "hard_negatives", "errors"):
        assert evaluation[key] == baseline[key]
    o = evaluation["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (1, 4, 3)
    assert evaluation["counts"]["excluded_query_ids"] == [2]
    assert evaluation["hard_negatives"]["mapped_predictions_counted_as_fp"] == 1


def test_gold_overlap_counts_eligible_gold_by_number_of_overlapping_predictions():
    records, rows = pairs()
    assert wl_eval.gold_overlap(records, rows) == {"none": 0, "one": 3, "two_or_more": 1, "exact_span_any_label": 2}


def test_main_writes_four_evaluation_outputs_without_touching_inputs(tmp_path, monkeypatch):
    records, rows = pairs()
    (tmp_path / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    summary = {"reconstruction": {"words": 20, "multi_subword_words": 2, "words_with_conflicting_subword_labels": 1,
                                  "invalid_sequences": 3, "records_with_invalid_sequences": 1,
                                  "invalid_sequences_by_reason": {"starts with I-/L- (no B-)": 3},
                                  "invalid_sequences_by_type": {"HOSP": 3}}}
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(wl_eval, "load_dataset", lambda: records)

    evaluation = wl_eval.main(results_dir=tmp_path)

    assert all((tmp_path / name).read_bytes() == data for name, data in before.items())
    assert json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8")) == evaluation
    assert len((tmp_path / "false_positives.jsonl").read_text().splitlines()) == 4
    assert len((tmp_path / "false_negatives.jsonl").read_text().splitlines()) == 3
    report = (tmp_path / "evaluation_report.md").read_text(encoding="utf-8")
    assert report.startswith("# OBI RoBERTa word-level BILOU evaluation on ASQ-PHI")
    assert "| NAME | 1 | 0 | 1 | 1 |" in report
    assert "Invalid BILOU sequences: 3 in 1 records." in report
    assert "diagnostic only, not a metric" in report
