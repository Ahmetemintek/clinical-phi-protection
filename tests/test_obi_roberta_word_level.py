import json
from types import SimpleNamespace

import pytest

from benchmarking import run_obi_roberta_word_level as wl
from benchmarking.data.loader import DatasetRecord
from benchmarking.run_obi_roberta_word_level import conflicting_words, group_words, reconstruct_bilou

Q = "Anna S. seen at UCSF on April 12, 2023 (MRN 998877)."


def toks(query, pieces):
    """Fake token predictions from (piece, label, word_id, score); offsets are found left to right."""
    out, pos = [], 0
    for piece, label, word_id, score in pieces:
        start = query.index(piece, pos)
        pos = start + len(piece)
        out.append({"token": piece, "token_id": 0, "label": label, "score": score,
                    "start": start, "end": pos, "word_id": word_id})
    return out


def words(query, labelled):
    """One-subword words from (text, label)."""
    return group_words(query, toks(query, [(t, label, i, 0.9) for i, (t, label) in enumerate(labelled)]))


def test_group_words_uses_first_subword_label_and_full_word_span():
    ws = group_words(Q, toks(Q, [("UC", "U-HOSP", 0, 0.8), ("SF", "U-HOSP", 0, 0.6),
                                 ("9988", "U-ID", 1, 0.7), ("77", "L-ID", 1, 0.5)]))
    assert [(w["text"], w["label"], w["score"]) for w in ws] == [("UCSF", "U-HOSP", 0.8), ("998877", "U-ID", 0.7)]
    assert ws[1]["subwords"] == [["9988", "U-ID"], ["77", "L-ID"]]
    assert [w["text"] for w in conflicting_words(ws)] == ["998877"]


def test_group_words_fails_loudly_on_bad_word_ids_or_spans():
    with pytest.raises(ValueError, match="no word id"):
        group_words(Q, toks(Q, [("Anna", "O", None, 0.9)]))
    with pytest.raises(ValueError, match="not contiguous"):
        group_words(Q, toks(Q, [("Anna", "O", 0, 0.9), ("S", "O", 1, 0.9), (".", "O", 0, 0.9)]))
    bad = [{"token": "Ġ", "token_id": 0, "label": "O", "score": 1.0, "start": 4, "end": 5, "word_id": 0}]
    with pytest.raises(ValueError, match="surrounding whitespace"):
        group_words(Q, bad)


def test_reconstruct_emits_only_valid_bilou_sequences_with_mapped_labels():
    entities, invalid = reconstruct_bilou(Q, words(Q, [
        ("Anna", "B-PATIENT"), ("S", "L-PATIENT"), (".", "O"),
        ("UCSF", "U-HOSP"),
        ("April", "B-DATE"), ("12", "I-DATE"), (",", "I-DATE"), ("2023", "L-DATE"),
        ("998877", "U-ID"),
    ]))
    assert invalid == []
    assert [(e["text"], e["original_label"], e["standardized_label"]) for e in entities] == [
        ("Anna S", "PATIENT", "NAME"), ("UCSF", "HOSP", "GEOGRAPHIC_LOCATION"),
        ("April 12, 2023", "DATE", "DATE"), ("998877", "ID", None)]
    assert all(Q[e["start"]:e["end"]] == e["text"] and e["source"] == "obi_roberta_word_level" for e in entities)
    assert entities[0]["score"] == pytest.approx(0.9)


@pytest.mark.parametrize("labelled, reason", [
    ([("April", "I-DATE"), ("12", "L-DATE")], "starts with I-/L- (no B-)"),
    ([("April", "B-DATE"), ("12", "O")], "B- not closed by L- (followed by O)"),
    ([("April", "B-DATE"), ("12", "L-PHONE")], "B- not closed by L- (type changed)"),
    ([("April", "B-DATE"), ("12", "B-DATE"), ("2023", "L-DATE")], "B- not closed by L- (followed by B-)"),
    ([("April", "B-DATE"), ("12", "U-DATE")], "B- not closed by L- (followed by U-)"),
    ([("April", "B-DATE"), ("12", "I-DATE")], "B- not closed by L- (end of text)"),
    ([("April", "I-DATE")], "starts with I-/L- (no B-) (end of text)"),
])
def test_invalid_sequences_are_recorded_with_a_reason(labelled, reason):
    _, invalid = reconstruct_bilou(Q, words(Q, labelled))
    assert invalid[0]["reason"] == reason
    assert invalid[0]["words"][0]["text"] == "April"


def test_type_change_records_both_the_open_sequence_and_the_orphan():
    entities, invalid = reconstruct_bilou(Q, words(Q, [("April", "B-DATE"), ("12", "L-PHONE")]))
    assert entities == []
    assert [(i["text"], i["type"], i["reason"]) for i in invalid] == [
        ("April", "DATE", "B- not closed by L- (type changed)"), ("12", "PHONE", "starts with I-/L- (no B-)")]


def test_main_writes_outputs_with_consistent_counts(tmp_path, monkeypatch):
    neg = "Dose of metformin at 55?"
    records = [DatasetRecord(0, Q, True, []), DatasetRecord(1, neg, False, [])]
    fake_tokens = {
        Q: toks(Q, [("Anna", "B-PATIENT", 0, 0.9), ("S", "L-PATIENT", 1, 0.8), ("UC", "U-HOSP", 2, 0.9),
                    ("SF", "O", 2, 0.4), ("April", "I-DATE", 3, 0.7)]),
        neg: toks(neg, [("55", "U-AGE", 0, 0.9)]),
    }
    detector = SimpleNamespace(tokenizer=None, pipeline=SimpleNamespace(model=None), max_length=512,
                               token_count=lambda text: len(fake_tokens[text]) + 2)
    monkeypatch.setattr(wl, "load_dataset", lambda: records)
    monkeypatch.setattr(wl, "ObiRobertaDetector", lambda: detector)
    monkeypatch.setattr(wl, "token_predictions", lambda text, tokenizer, model: fake_tokens[text])

    summary = wl.main(output_dir=tmp_path)

    read = lambda name: [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]
    rows, token_rows, invalid = read("predictions.jsonl"), read("token_predictions.jsonl"), read("invalid_sequences.jsonl")
    assert [r["query_id"] for r in rows] == [r["query_id"] for r in token_rows] == [0, 1]
    assert [(p["text"], p["standardized_label"]) for p in rows[0]["predictions"]] == [
        ("Anna S", "NAME"), ("UCSF", "GEOGRAPHIC_LOCATION")]
    assert [(i["query_id"], i["text"]) for i in invalid] == [(0, "April")]
    assert token_rows[0]["conflicting_words"][0]["text"] == "UCSF"
    assert summary["predictions"]["total"] == 3 and summary["predictions"]["unmapped"] == 1
    assert summary["reconstruction"]["invalid_sequences"] == 1
    assert summary["reconstruction"]["words_with_conflicting_subword_labels"] == 1
    assert summary["detector"] == "obi_roberta_word_level"
    assert json.loads((tmp_path / "summary.json").read_text()) == summary
    assert set(json.loads((tmp_path / "samples.json").read_text())) == {"AGE", "HOSP", "PATIENT"}


def test_main_rejects_queries_over_the_length_limit(tmp_path, monkeypatch):
    detector = SimpleNamespace(tokenizer=None, pipeline=SimpleNamespace(model=None), max_length=3,
                               token_count=lambda text: 10)
    monkeypatch.setattr(wl, "load_dataset", lambda: [DatasetRecord(7, Q, True, [])])
    monkeypatch.setattr(wl, "ObiRobertaDetector", lambda: detector)
    with pytest.raises(ValueError, match="query_id=7"):
        wl.main(output_dir=tmp_path)
    assert not any(tmp_path.iterdir())
