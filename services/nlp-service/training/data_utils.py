"""Shared dataset and metric helpers for French NER fine-tuning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ENTITY_LABELS: tuple[str, ...] = (
    "SECTEUR",
    "NACE",
    "CERTIF",
    "ZONE",
    "TAILLE",
    "PARTENAIRE",
    "ORG",
    "LEGAL",
    "MONTANT",
    "DUREE",
    "OBLIGATION",
    "EXCLUSIVITE",
    "CONFIDENTIALITE",
)

BIO_LABELS: list[str] = ["O"] + [f"{prefix}-{label}" for label in ENTITY_LABELS for prefix in ("B", "I")]


@dataclass(frozen=True)
class SpanEntity:
    """One character-based entity span from the JSONL dataset."""

    label: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class NERExample:
    """One annotated example loaded from JSONL."""

    sample_id: str
    text: str
    entities: tuple[SpanEntity, ...]


class TokenClassificationDataset:
    """Minimal dataset wrapper compatible with HuggingFace Trainer."""

    def __init__(self, encodings: dict[str, list[Any]], labels: list[list[int]]) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: value[index] for key, value in self.encodings.items()}
        item["labels"] = self.labels[index]
        return item


def label_maps() -> tuple[dict[str, int], dict[int, str]]:
    """Return deterministic label/id mappings for BIO tagging."""
    label_to_id = {label: index for index, label in enumerate(BIO_LABELS)}
    id_to_label = {index: label for label, index in label_to_id.items()}
    return label_to_id, id_to_label


def load_examples(jsonl_path: str | Path) -> list[NERExample]:
    """Load and validate one JSONL annotation file."""
    path = Path(jsonl_path)
    examples: list[NERExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            payload = json.loads(line)
            examples.append(_parse_example(payload, path, line_number))
    return examples


def build_dataset(tokenizer: Any, examples: list[NERExample], max_length: int) -> TokenClassificationDataset:
    """Tokenize examples and align character spans to BIO labels."""
    label_to_id, _ = label_maps()
    encodings: dict[str, list[Any]] = {"input_ids": [], "attention_mask": []}
    labels: list[list[int]] = []

    for example in examples:
        tokenized = tokenizer(
            example.text,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = tokenized["offset_mapping"]
        example_labels = align_labels_with_offsets(example, offsets, label_to_id)

        encodings["input_ids"].append(tokenized["input_ids"])
        encodings["attention_mask"].append(tokenized["attention_mask"])
        labels.append(example_labels)

    return TokenClassificationDataset(encodings=encodings, labels=labels)


def align_labels_with_offsets(
    example: NERExample,
    offsets: list[tuple[int, int]],
    label_to_id: dict[str, int],
) -> list[int]:
    """Convert character spans into token-level BIO label ids."""
    char_map: list[tuple[str, int] | None] = [None] * len(example.text)
    for entity in example.entities:
        for index in range(entity.start, entity.end):
            if char_map[index] is not None:
                raise ValueError(f"Overlapping entity span in sample {example.sample_id}")
            char_map[index] = (entity.label, entity.start)

    labels: list[int] = []
    for start, end in offsets:
        if start == end:
            labels.append(-100)
            continue

        token_tags = {item for item in char_map[start:end] if item is not None}
        if not token_tags:
            labels.append(label_to_id["O"])
            continue
        if len(token_tags) > 1:
            raise ValueError(
                f"Token overlaps multiple entities in sample {example.sample_id} at chars {start}:{end}"
            )

        label, entity_start = token_tags.pop()
        prefix = "B" if entity_start >= start and entity_start < end else "I"
        labels.append(label_to_id[f"{prefix}-{label}"])

    return labels


def compute_token_metrics(predictions: Any, labels: Any, id_to_label: dict[int, str]) -> dict[str, float]:
    """Compute token-level metrics excluding special tokens and the O label."""
    counts: dict[str, dict[str, int]] = {label: {"tp": 0, "fp": 0, "fn": 0} for label in ENTITY_LABELS}
    total = 0
    correct = 0

    for predicted_row, label_row in zip(predictions, labels):
        for predicted_id, true_id in zip(predicted_row, label_row):
            if true_id == -100:
                continue
            predicted_label = id_to_label[int(predicted_id)]
            true_label = id_to_label[int(true_id)]
            total += 1
            if predicted_label == true_label:
                correct += 1

            predicted_root = _root_label(predicted_label)
            true_root = _root_label(true_label)

            if predicted_root == true_root and true_root is not None:
                counts[true_root]["tp"] += 1
                continue
            if predicted_root is not None:
                counts[predicted_root]["fp"] += 1
            if true_root is not None:
                counts[true_root]["fn"] += 1

    tp = sum(item["tp"] for item in counts.values())
    fp = sum(item["fp"] for item in counts.values())
    fn = sum(item["fn"] for item in counts.values())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    metrics = {
        "accuracy": correct / total if total else 0.0,
        "precision_micro": precision,
        "recall_micro": recall,
        "f1_micro": f1,
    }

    for label, values in counts.items():
        label_precision = values["tp"] / (values["tp"] + values["fp"]) if (values["tp"] + values["fp"]) else 0.0
        label_recall = values["tp"] / (values["tp"] + values["fn"]) if (values["tp"] + values["fn"]) else 0.0
        label_f1 = (
            2 * label_precision * label_recall / (label_precision + label_recall)
            if (label_precision + label_recall)
            else 0.0
        )
        metrics[f"{label.lower()}_f1"] = label_f1

    return metrics


def _parse_example(payload: dict[str, Any], path: Path, line_number: int) -> NERExample:
    """Parse and validate one JSONL example payload."""
    sample_id = str(payload["id"])
    text = str(payload["text"])
    entities = tuple(
        SpanEntity(
            label=str(entity["label"]),
            start=int(entity["start"]),
            end=int(entity["end"]),
            text=str(entity["text"]),
        )
        for entity in payload.get("entities", [])
    )

    for entity in entities:
        if entity.label not in ENTITY_LABELS:
            raise ValueError(f"Unknown label {entity.label!r} in {path}:{line_number}")
        if entity.start < 0 or entity.end <= entity.start or entity.end > len(text):
            raise ValueError(f"Invalid span for {entity.label!r} in {path}:{line_number}")
        if text[entity.start:entity.end] != entity.text:
            raise ValueError(
                f"Span text mismatch for {entity.label!r} in {path}:{line_number}: "
                f"{text[entity.start:entity.end]!r} != {entity.text!r}"
            )

    _ensure_no_overlap(sample_id, text, entities)
    return NERExample(sample_id=sample_id, text=text, entities=entities)


def _ensure_no_overlap(sample_id: str, text: str, entities: tuple[SpanEntity, ...]) -> None:
    """Reject overlapping spans in annotation data."""
    occupied = [False] * len(text)
    for entity in entities:
        for index in range(entity.start, entity.end):
            if occupied[index]:
                raise ValueError(f"Overlapping annotation spans in sample {sample_id}")
            occupied[index] = True


def _root_label(tag: str) -> str | None:
    """Return the entity root from a BIO tag, ignoring O."""
    if tag == "O":
        return None
    return tag.split("-", maxsplit=1)[1]
