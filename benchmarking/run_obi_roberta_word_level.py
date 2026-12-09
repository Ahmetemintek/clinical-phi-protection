"""Experimental variant: OBI DeID RoBERTa with strict word-level BILOU reconstruction.

Usage (from the project root):
    python -m benchmarking.run_obi_roberta_word_level

Same checkpoint, pinned revision and CPU setup as the OBI RoBERTa pipeline baseline
(the model and tokenizer are taken from ObiRobertaDetector), but entities are built
from the model's token-level BILOU labels instead of the pipeline's "simple" aggregation:

  1. Subword tokens are grouped into words with the fast tokenizer's `word_ids()`.
     Each word takes the label and score of its first subword and the character span
     from its first subword's start to its last subword's end.
  2. Strict BILOU is applied across words: `U-X`, or `B-X (I-X)* L-X`, is one entity.
     Any other sequence is recorded as invalid and produces no entity.

No punctuation repair, merging, thresholds or filtering. Entity score is the mean of
its words' scores. Labels are mapped with DETECTOR_LABEL_MAPPINGS["obi_roberta"].

Writes to results/obi_roberta_word_level/:
  - token_predictions.jsonl: per query, every non-special token (text, id, label, score,
                             offsets, word id) and the words whose subwords disagree
  - predictions.jsonl:       per query, the reconstructed entities (same format as the baseline)
  - invalid_sequences.jsonl: one line per invalid BILOU sequence
  - summary.json:            counts and latency (no gold-based metrics)
  - samples.json:            up to 3 example records per original label

Latency per query covers tokenisation, the forward pass and reconstruction; model
loading is timed separately. Queries longer than the model's maximum input length
stop the run before inference; nothing is truncated.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from benchmarking.data.loader import load_dataset
from benchmarking.detectors.clinical_transformer import MODEL_NAME, MODEL_REVISION, ObiRobertaDetector
from benchmarking.detectors.label_mapping import DETECTOR_LABEL_MAPPINGS
from benchmarking.run_obi_roberta import check_query_lengths
from benchmarking.run_presidio import check_output, count_sorted, summarize, write_json, write_jsonl

DETECTOR = "obi_roberta_word_level"
MAPPING = DETECTOR_LABEL_MAPPINGS["obi_roberta"]
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "results" / DETECTOR
SAMPLES_PER_LABEL = 3


def token_predictions(text: str, tokenizer, model) -> list[dict]:
    """Run the model once on `text` and return its non-special tokens with label, score, offsets and word id."""
    import torch

    enc = tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True, return_tensors="pt")
    offsets = enc.pop("offset_mapping")[0].tolist()
    special = enc.pop("special_tokens_mask")[0].tolist()
    word_ids = enc.word_ids()
    with torch.no_grad():
        logits = model(**enc).logits[0]
    scores, label_ids = torch.softmax(logits, dim=-1).max(dim=-1)
    input_ids = enc["input_ids"][0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    return [{"token": tokens[i], "token_id": input_ids[i], "label": model.config.id2label[label_ids[i].item()],
             "score": scores[i].item(), "start": offsets[i][0], "end": offsets[i][1], "word_id": word_ids[i]}
            for i in range(len(tokens)) if not special[i]]


def group_words(text: str, tokens: list[dict]) -> list[dict]:
    """Group consecutive tokens with the same word id into words labelled by their first subword.

    Raises ValueError if a token has no word id, a word's subwords are not contiguous,
    or a word span is empty or has surrounding whitespace.
    """
    words: list[dict] = []
    seen = set()
    for t in tokens:
        wid = t["word_id"]
        if wid is None:
            raise ValueError(f"token {t['token']!r} at [{t['start']}, {t['end']}) has no word id")
        if words and words[-1]["word_id"] == wid:
            words[-1]["end"] = t["end"]
            words[-1]["subwords"].append([t["token"], t["label"]])
            continue
        if wid in seen:
            raise ValueError(f"word id {wid} is not contiguous in the token sequence")
        seen.add(wid)
        words.append({"word_id": wid, "start": t["start"], "end": t["end"], "label": t["label"],
                      "score": t["score"], "subwords": [[t["token"], t["label"]]]})
    for w in words:
        w["text"] = text[w["start"]:w["end"]]
        if not w["text"] or w["text"] != w["text"].strip():
            raise ValueError(f"word span [{w['start']}, {w['end']}) -> {w['text']!r} is empty or has surrounding whitespace")
    return words


def reconstruct_bilou(text: str, units: list[dict]) -> tuple[list[dict], list[dict]]:
    """Strict BILOU over `units` (dicts with text, label, score, start, end), in order.

    Returns (entities, invalid_sequences). An entity is a single `U-X` unit or
    `B-X (I-X)* L-X`; every other non-O sequence is returned as invalid with a reason.
    """
    entities, invalid = [], []
    current, current_type, orphan = [], None, False

    def summary(units_):
        return [{"text": u["text"], "label": u["label"], "start": u["start"], "end": u["end"]} for u in units_]

    def close(reason):
        nonlocal current, current_type, orphan
        if current:
            start, end = current[0]["start"], current[-1]["end"]
            invalid.append({"reason": reason, "type": current_type, "text": text[start:end],
                            "start": start, "end": end, "words": summary(current)})
        current, current_type, orphan = [], None, False

    def emit(units_, etype):
        start, end = units_[0]["start"], units_[-1]["end"]
        entities.append({"text": text[start:end], "original_label": etype, "standardized_label": MAPPING.get(etype),
                         "start": start, "end": end, "score": sum(u["score"] for u in units_) / len(units_),
                         "source": DETECTOR})

    for u in units:
        label = u["label"]
        prefix, _, etype = label.partition("-")
        if label == "O":
            close("starts with I-/L- (no B-)" if orphan else "B- not closed by L- (followed by O)")
        elif prefix == "U":
            close("starts with I-/L- (no B-)" if orphan else "B- not closed by L- (followed by U-)")
            emit([u], etype)
        elif prefix == "B":
            close("starts with I-/L- (no B-)" if orphan else "B- not closed by L- (followed by B-)")
            current, current_type = [u], etype
        elif prefix in ("I", "L"):
            if current and etype == current_type:
                current.append(u)
            else:
                close("starts with I-/L- (no B-)" if orphan else "B- not closed by L- (type changed)")
                current, current_type, orphan = [u], etype, True
            if prefix == "L":
                if orphan:
                    close("starts with I-/L- (no B-)")
                else:
                    emit(current, etype)
                    current, current_type = [], None
        else:
            raise ValueError(f"unexpected label {label!r}")
    close("starts with I-/L- (no B-) (end of text)" if orphan else "B- not closed by L- (end of text)")
    return entities, invalid


def conflicting_words(words: list[dict]) -> list[dict]:
    """Words whose subwords have different predicted labels (the first subword's label is used)."""
    return [{"text": w["text"], "start": w["start"], "end": w["end"], "label": w["label"], "subwords": w["subwords"]}
            for w in words if len({label for _, label in w["subwords"]}) > 1]


def select_samples(token_rows: list[dict], rows: list[dict], invalid_rows: list[dict],
                   per_label: int = SAMPLES_PER_LABEL) -> dict[str, list[dict]]:
    """Up to `per_label` records per original label, spread evenly over the records that contain it."""
    invalid_by_query: dict[int, list[dict]] = {}
    for inv in invalid_rows:
        invalid_by_query.setdefault(inv["query_id"], []).append(inv)
    records_by_label: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        for label in sorted({p["original_label"] for p in row["predictions"]}):
            records_by_label.setdefault(label, []).append(i)

    samples = {}
    for label in sorted(records_by_label):
        indices = records_by_label[label]
        if len(indices) > per_label:
            step = (len(indices) - 1) / (per_label - 1)
            indices = [indices[round(k * step)] for k in range(per_label)]
        samples[label] = [{
            "query_id": rows[i]["query_id"],
            "query": rows[i]["text"],
            "tokens": [[t["token"], t["label"], round(t["score"], 4), t["start"], t["end"], t["word_id"]]
                       for t in token_rows[i]["tokens"]],
            "predictions": rows[i]["predictions"],
            "invalid_sequences": invalid_by_query.get(rows[i]["query_id"], []),
        } for i in indices]
    return samples


def main(output_dir: Path = OUTPUT_DIR) -> dict:
    records = load_dataset()
    print(f"Loaded {len(records)} records")
    load_start = time.perf_counter()
    detector = ObiRobertaDetector()
    model_loading_s = time.perf_counter() - load_start
    check_query_lengths(records, detector)
    print(f"All queries fit within {detector.max_length} tokens")
    tokenizer, model = detector.tokenizer, detector.pipeline.model

    token_rows, rows, invalid_rows = [], [], []
    n_words = n_multi_subword = 0
    for record in records:
        start = time.perf_counter()
        tokens = token_predictions(record.text, tokenizer, model)
        words = group_words(record.text, tokens)
        entities, invalid = reconstruct_bilou(record.text, words)
        latency_ms = (time.perf_counter() - start) * 1000.0

        n_words += len(words)
        n_multi_subword += sum(1 for w in words if len(w["subwords"]) > 1)
        token_rows.append({"query_id": record.query_id, "text": record.text, "has_phi": record.has_phi,
                           "tokens": tokens, "conflicting_words": conflicting_words(words)})
        rows.append({"query_id": record.query_id, "text": record.text, "has_phi": record.has_phi,
                     "latency_ms": latency_ms,
                     "predictions": sorted(entities, key=lambda e: (e["start"], e["end"], e["original_label"]))})
        invalid_rows += [{"query_id": record.query_id, **inv} for inv in invalid]
    check_output(records, rows)

    conflicts = [w for row in token_rows for w in row["conflicting_words"]]
    summary = summarize(rows)
    summary["detector"] = DETECTOR
    summary["model"] = {"name": MODEL_NAME, "revision": MODEL_REVISION, "device": "cpu",
                        "max_input_tokens": detector.max_length}
    summary["model_loading_s"] = model_loading_s
    summary["latency_ms_scope"] = "per query: tokenisation, forward pass and reconstruction; excludes model loading"
    summary["reconstruction"] = {
        "tokens": sum(len(row["tokens"]) for row in token_rows),
        "words": n_words,
        "multi_subword_words": n_multi_subword,
        "words_with_conflicting_subword_labels": len(conflicts),
        "invalid_sequences": len(invalid_rows),
        "records_with_invalid_sequences": len({inv["query_id"] for inv in invalid_rows}),
        "invalid_sequences_by_reason": count_sorted(Counter(inv["reason"] for inv in invalid_rows)),
        "invalid_sequences_by_type": count_sorted(Counter(inv["type"] for inv in invalid_rows)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "token_predictions.jsonl", token_rows)
    write_jsonl(output_dir / "predictions.jsonl", rows)
    write_jsonl(output_dir / "invalid_sequences.jsonl", invalid_rows)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "samples.json", select_samples(token_rows, rows, invalid_rows))
    print(f"Wrote token predictions, predictions, invalid sequences, summary and samples to {output_dir}")
    return summary


if __name__ == "__main__":
    main()
