import json
import sys
import types

import numpy as np
import pytest

from benchmarking import run_obi_roberta
from benchmarking.data.loader import DatasetRecord, GoldEntity
from benchmarking.detectors.base import DetectedEntity
from benchmarking.detectors.clinical_transformer import MODEL_NAME, MODEL_REVISION, ObiRobertaDetector
from benchmarking.detectors.label_mapping import DETECTOR_LABEL_MAPPINGS
from benchmarking.detectors.runner import run_detector
from benchmarking.run_obi_roberta import check_query_lengths

TEXT = ("Patient Anna S., 34, seen by Dr. Lee at Methodist Hospital in Boston on April 12, 2023 "
        "(ID 987654321, tel 555-0100, anna@example.com, Acme Corp, Room 12).")


def hf_entity(text, label, score=0.9):
    """One aggregated entity as the HF pipeline returns it: plain label, numpy score, `word` with a leading space."""
    start = TEXT.index(text)
    return {"entity_group": label, "score": np.float32(score), "word": " " + text,
            "start": start, "end": start + len(text)}


class FakeTokenizer:
    is_fast = True
    model_max_length = 512

    def __call__(self, text):
        return {"input_ids": [0] + [1] * len(text.split()) + [2]}


class FakePipeline:
    def __init__(self, outputs):
        self.outputs = outputs
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return [dict(o) for o in self.outputs]


@pytest.fixture
def fake_hf(monkeypatch):
    """Installs a fake `transformers` module so tests never download or load the model.

    Set `fake_hf.outputs` (and optionally `fake_hf.tokenizer`) before creating the detector.
    """
    state = types.SimpleNamespace(outputs=[], tokenizer=FakeTokenizer(), pipeline=None,
                                  tokenizer_loads=[], model_loads=[], pipeline_builds=[])

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(name, **kwargs):
            state.tokenizer_loads.append((name, kwargs))
            return state.tokenizer

    class AutoModelForTokenClassification:
        @staticmethod
        def from_pretrained(name, **kwargs):
            state.model_loads.append((name, kwargs))
            return types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=514))

    def pipeline(task, **kwargs):
        state.pipeline_builds.append((task, kwargs))
        state.pipeline = FakePipeline(state.outputs)
        return state.pipeline

    module = types.ModuleType("transformers")
    module.AutoTokenizer = AutoTokenizer
    module.AutoModelForTokenClassification = AutoModelForTokenClassification
    module.pipeline = pipeline
    monkeypatch.setitem(sys.modules, "transformers", module)
    return state


def test_pinned_model_and_pipeline_loaded_once_with_simple_aggregation_on_cpu(fake_hf):
    det = ObiRobertaDetector()
    det.detect(TEXT)
    det.detect(TEXT)

    assert det.name == "obi_roberta"
    pinned = (MODEL_NAME, {"revision": MODEL_REVISION})
    assert fake_hf.tokenizer_loads == [pinned] and fake_hf.model_loads == [pinned]
    assert MODEL_REVISION == "78f2152eb93ddd817290ce8dbe46f1a6685e09fc"
    assert len(fake_hf.pipeline_builds) == 1
    task, kwargs = fake_hf.pipeline_builds[0]
    assert task == "token-classification"
    assert kwargs["aggregation_strategy"] == "simple" and kwargs["device"] == -1
    assert kwargs["tokenizer"] is fake_hf.tokenizer
    assert fake_hf.pipeline.calls == [TEXT, TEXT]


def test_converts_pipeline_output_and_preserves_plain_labels(fake_hf):
    # A split multi-token entity ("Anna" + "S") is kept as two predictions, not merged.
    fake_hf.outputs = [hf_entity("Anna", "PATIENT", 0.98), hf_entity("S", "PATIENT", 0.7)]
    entities = ObiRobertaDetector().detect(TEXT)

    assert entities == [
        DetectedEntity(text="Anna", original_label="PATIENT", start=8, end=12,
                       score=pytest.approx(0.98), source="obi_roberta"),
        DetectedEntity(text="S", original_label="PATIENT", start=13, end=14,
                       score=pytest.approx(0.7), source="obi_roberta"),
    ]
    for e in entities:
        assert type(e.start) is int and type(e.end) is int and type(e.score) is float
        assert e.text == TEXT[e.start:e.end]  # from offsets, not the pipeline's `word`


def test_empty_output(fake_hf):
    det = ObiRobertaDetector()
    assert det.detect(TEXT) == []
    assert run_detector(det, TEXT).entities == []


def test_slow_tokenizer_rejected(fake_hf):
    fake_hf.tokenizer = FakeTokenizer()
    fake_hf.tokenizer.is_fast = False
    with pytest.raises(RuntimeError, match="fast tokenizer"):
        ObiRobertaDetector()
    assert fake_hf.pipeline_builds == []


def test_max_length_and_token_count(fake_hf):
    det = ObiRobertaDetector()
    assert det.max_length == 512  # min(model_max_length, 514 - 2)
    assert det.token_count("a b c") == 5  # includes the 2 special tokens


def test_obi_roberta_mapping_contains_only_agreed_labels():
    assert DETECTOR_LABEL_MAPPINGS["obi_roberta"] == {
        "PATIENT": "NAME",
        "STAFF": "NAME",
        "DATE": "DATE",
        "LOC": "GEOGRAPHIC_LOCATION",
        "HOSP": "GEOGRAPHIC_LOCATION",
        "PHONE": "PHONE_NUMBER",
        "EMAIL": "EMAIL_ADDRESS",
    }


def test_runner_applies_obi_roberta_mapping_and_keeps_unmapped(fake_hf):
    fake_hf.outputs = [
        hf_entity("Anna", "PATIENT"),
        hf_entity("34", "AGE"),
        hf_entity("Lee", "STAFF"),
        hf_entity("Methodist Hospital", "HOSP"),
        hf_entity("Boston", "LOC"),
        hf_entity("April 12, 2023", "DATE"),
        hf_entity("987654321", "ID"),
        hf_entity("555-0100", "PHONE"),
        hf_entity("anna@example.com", "EMAIL"),
        hf_entity("Acme Corp", "PATORG"),
        hf_entity("Room 12", "OTHERPHI"),
    ]
    result = run_detector(ObiRobertaDetector(), TEXT)  # default DETECTOR_LABEL_MAPPINGS

    assert [(e.original_label, e.standardized_label) for e in result.entities] == [
        ("PATIENT", "NAME"),
        ("AGE", None),          # unmapped labels are kept, not guessed
        ("STAFF", "NAME"),
        ("HOSP", "GEOGRAPHIC_LOCATION"),
        ("LOC", "GEOGRAPHIC_LOCATION"),
        ("DATE", "DATE"),
        ("ID", None),
        ("PHONE", "PHONE_NUMBER"),
        ("EMAIL", "EMAIL_ADDRESS"),
        ("PATORG", None),
        ("OTHERPHI", None),
    ]
    assert all(e.text == TEXT[e.start:e.end] for e in result.entities)


class FakeObiRoberta:
    """Stands in for ObiRobertaDetector in script tests; counts whitespace tokens + 2 special tokens."""

    name = "obi_roberta"

    def __init__(self, outputs, max_length=512):
        self.outputs = outputs
        self.max_length = max_length
        self.received = []

    def token_count(self, text):
        return len(text.split()) + 2

    def detect(self, text):
        self.received.append(text)
        return list(self.outputs.get(text, []))


def entity(text, query, label, score=0.9):
    start = query.index(text)
    return DetectedEntity(text=text, original_label=label, start=start, end=start + len(text),
                          score=score, source="obi_roberta")


POSITIVE = "Patient Anna S. was seen on April 12, 2023."
NEGATIVE = "What is the usual dose of metformin?"
RECORDS = [
    DatasetRecord(query_id=0, text=POSITIVE, has_phi=True,
                  entities=[GoldEntity("Anna S.", "NAME", 8, 15, "matched")]),
    DatasetRecord(query_id=1, text=NEGATIVE, has_phi=False, entities=[]),
]
OUTPUTS = {POSITIVE: [entity("Anna", POSITIVE, "PATIENT"), entity("April 12,", POSITIVE, "DATE"),
                      entity("2023", POSITIVE, "DATE")]}


def test_check_query_lengths():
    check_query_lengths(RECORDS, FakeObiRoberta({}, max_length=11))  # longest query: 9 + 2 tokens

    with pytest.raises(ValueError, match=r"1 queries exceed .* 10 tokens: query_id=0 \(11 tokens\)"):
        check_query_lengths(RECORDS, FakeObiRoberta({}, max_length=10))


def test_main_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(run_obi_roberta, "load_dataset", lambda: RECORDS)
    monkeypatch.setattr(run_obi_roberta, "ObiRobertaDetector", lambda: FakeObiRoberta(OUTPUTS))

    summary = run_obi_roberta.main(output_dir=tmp_path / "obi_roberta")

    out = tmp_path / "obi_roberta"
    rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["query_id"] for row in rows] == [0, 1]
    assert [(p["text"], p["original_label"], p["standardized_label"], p["source"])
            for p in rows[0]["predictions"]] == [
        ("Anna", "PATIENT", "NAME", "obi_roberta"),
        ("April 12,", "DATE", "DATE", "obi_roberta"),
        ("2023", "DATE", "DATE", "obi_roberta"),
    ]
    assert summary["detector"] == "obi_roberta"
    assert json.loads((out / "summary.json").read_text(encoding="utf-8")) == summary
    assert set(json.loads((out / "samples.json").read_text(encoding="utf-8"))) == {"PATIENT", "DATE"}


def test_main_stops_before_inference_when_a_query_is_too_long(tmp_path, monkeypatch):
    detector = FakeObiRoberta(OUTPUTS, max_length=10)
    monkeypatch.setattr(run_obi_roberta, "load_dataset", lambda: RECORDS)
    monkeypatch.setattr(run_obi_roberta, "ObiRobertaDetector", lambda: detector)

    with pytest.raises(ValueError, match="query_id=0"):
        run_obi_roberta.main(output_dir=tmp_path / "obi_roberta")
    assert detector.received == []
    assert not (tmp_path / "obi_roberta").exists()
