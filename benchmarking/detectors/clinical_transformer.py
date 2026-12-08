"""OBI DeID RoBERTa detector (`obi/deid_roberta_i2b2`, pinned revision), CPU only.

Uses the Hugging Face token-classification pipeline with
aggregation_strategy="simple" and returns its `entity_group` unchanged in
`original_label`. The pipeline reports plain entity types (e.g. "PATIENT",
"DATE"). Because "simple" grouping only understands B-/I- prefixes, a
multi-token entity tagged with this model's BILOU labels can be returned as
several adjacent predictions (e.g. "Anna" and "S" for "Anna S."). Predictions
are kept as emitted: no merging, boundary repair or filtering. Mapping to ASQ-PHI
categories is done by the runner via DETECTOR_LABEL_MAPPINGS["obi_roberta"].

Queries are never truncated; `max_length` and `token_count` let callers reject
over-long queries before inference.
"""

from __future__ import annotations

from .base import DetectedEntity

MODEL_NAME = "obi/deid_roberta_i2b2"
MODEL_REVISION = "78f2152eb93ddd817290ce8dbe46f1a6685e09fc"


class ObiRobertaDetector:
    name = "obi_roberta"

    def __init__(self):
        # Imported here so this module can be imported where transformers/torch are not installed.
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        if not self.tokenizer.is_fast:
            raise RuntimeError(f"{MODEL_NAME}: a fast tokenizer is required for character offsets, "
                               f"got {type(self.tokenizer).__name__}")
        model = AutoModelForTokenClassification.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
        # RoBERTa position ids start after the padding index, so 2 positions are unusable.
        self.max_length = min(self.tokenizer.model_max_length, model.config.max_position_embeddings - 2)
        self.pipeline = pipeline("token-classification", model=model, tokenizer=self.tokenizer,
                                 aggregation_strategy="simple", device=-1)

    def token_count(self, text: str) -> int:
        """Number of tokens the model receives for `text`, including special tokens."""
        return len(self.tokenizer(text)["input_ids"])

    def detect(self, text: str) -> list[DetectedEntity]:
        entities = []
        for result in self.pipeline(text):
            start, end = int(result["start"]), int(result["end"])
            entities.append(DetectedEntity(
                text=text[start:end],
                original_label=result["entity_group"],
                start=start,
                end=end,
                score=float(result["score"]),
                source="obi_roberta",
            ))
        return entities
