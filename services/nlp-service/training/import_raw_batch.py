"""Import raw LLM-generated NER batches into validated JSONL training splits."""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from pathlib import Path
from typing import Any

from data_utils import ENTITY_LABELS
from data_utils import NERExample
from data_utils import SpanEntity
from data_utils import load_examples


LOGGER = logging.getLogger(__name__)

DEFAULT_SEED = 42


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for raw batch import."""
    parser = argparse.ArgumentParser(description="Import raw Claude/LLM NER batches into validated JSONL splits.")
    parser.add_argument("paths", nargs="+", help="One or more raw JSON or JSONL batch files to import.")
    parser.add_argument("--train-output", default="data/ner/train.jsonl")
    parser.add_argument("--valid-output", default="data/ner/valid.jsonl")
    parser.add_argument("--test-output", default="data/ner/test.jsonl")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--min-entities", type=int, default=3)
    parser.add_argument(
        "--no-merge-existing",
        action="store_true",
        help="Do not append imported examples to existing train/valid/test splits.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite outputs instead of merging existing data.")
    return parser.parse_args()


def main() -> None:
    """Load raw batches, resolve offsets locally, validate, and write JSONL splits."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    args = parse_args()

    imported_examples: list[NERExample] = []
    rejected_by_file: dict[str, list[dict[str, Any]]] = {}

    for path_str in args.paths:
        path = Path(path_str)
        raw_examples = _load_raw_examples(path)
        accepted, rejected = _convert_and_validate(
            raw_examples=raw_examples,
            min_entities=args.min_entities,
            source_name=path.stem,
        )
        imported_examples.extend(accepted)
        rejected_by_file[str(path)] = rejected
        _write_rejections(path, rejected)
        LOGGER.info(
            "Imported %s raw examples from %s: %s accepted, %s rejected",
            len(raw_examples),
            path,
            len(accepted),
            len(rejected),
        )

    imported_examples = _deduplicate_examples(imported_examples)

    shuffle_rng = random.Random(args.seed)
    shuffle_rng.shuffle(imported_examples)
    train_examples, valid_examples, test_examples = _split_examples(imported_examples)

    if not args.no_merge_existing and not args.overwrite:
        train_examples = _deduplicate_examples(_load_existing_output(args.train_output) + train_examples)
        valid_examples = _deduplicate_examples(_load_existing_output(args.valid_output) + valid_examples)
        test_examples = _deduplicate_examples(_load_existing_output(args.test_output) + test_examples)

    _write_final_examples(Path(args.train_output), train_examples)
    _write_final_examples(Path(args.valid_output), valid_examples)
    _write_final_examples(Path(args.test_output), test_examples)

    summary = {
        "imported_total": len(imported_examples),
        "train_examples": len(train_examples),
        "valid_examples": len(valid_examples),
        "test_examples": len(test_examples),
        "train_coverage": _coverage_stats(train_examples),
        "valid_coverage": _coverage_stats(valid_examples),
        "test_coverage": _coverage_stats(test_examples),
        "rejections": {path: len(rejected) for path, rejected in rejected_by_file.items()},
        "train_output": args.train_output,
        "valid_output": args.valid_output,
        "test_output": args.test_output,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _load_raw_examples(path: Path) -> list[dict[str, Any]]:
    """Load one raw JSON/JSONL batch and normalize it into example dicts."""
    if not path.exists():
        raise FileNotFoundError(f"Raw batch file not found: {path}")

    payload_text = path.read_text(encoding="utf-8").strip()
    if not payload_text:
        return []

    raw_items: list[Any]
    if path.suffix.lower() == ".jsonl":
        raw_items = [json.loads(line) for line in payload_text.splitlines() if line.strip()]
    else:
        payload = _coerce_payload(json.loads(payload_text))
        raw_items = payload

    normalized: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text") or item.get("texte") or "").strip()
        if not text:
            continue
        entities = _normalize_entities(item.get("entities") or item.get("entites") or [])
        normalized.append({"text": text, "entities": entities})
    return normalized


def _coerce_payload(payload: Any) -> list[Any]:
    """Normalize raw JSON payloads into a list of candidate examples."""
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if "text" in payload or "texte" in payload:
            return [payload]
        for key in ("examples", "items", "data", "results"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    raise ValueError("Raw batch must be a JSON list, a single example object, or an object containing examples/items.")


def _normalize_entities(raw_entities: Any) -> list[dict[str, str]]:
    """Normalize entity payloads into label/text pairs."""
    normalized: list[dict[str, str]] = []
    if not isinstance(raw_entities, list):
        return normalized

    for raw_entity in raw_entities:
        if not isinstance(raw_entity, dict):
            continue
        label = str(raw_entity.get("label") or raw_entity.get("etiquette") or "").strip().upper()
        text = str(raw_entity.get("text") or raw_entity.get("valeur") or "").strip()
        if label not in ENTITY_LABELS or not text:
            continue
        normalized.append({"label": label, "text": text})
    return normalized


def _convert_and_validate(
    raw_examples: list[dict[str, Any]],
    min_entities: int,
    source_name: str,
) -> tuple[list[NERExample], list[dict[str, Any]]]:
    """Convert raw examples into validated NERExample objects."""
    accepted: list[NERExample] = []
    rejected: list[dict[str, Any]] = []

    source_prefix = _slugify(source_name)
    for index, raw_example in enumerate(raw_examples, start=1):
        example_id = f"{source_prefix}-{index:04d}"
        text = raw_example["text"]
        entities = raw_example["entities"]
        try:
            span_entities = _build_span_entities(text, entities)
            if len(span_entities) < min_entities:
                raise ValueError(f"Example has fewer than {min_entities} entities")
            accepted.append(NERExample(sample_id=example_id, text=text, entities=tuple(span_entities)))
        except Exception as exc:
            rejected.append(
                {
                    "id": example_id,
                    "text": text,
                    "entities": entities,
                    "error": str(exc),
                }
            )
    return accepted, rejected


def _build_span_entities(text: str, entities: list[dict[str, str]]) -> list[SpanEntity]:
    """Resolve local character offsets from entity strings inside one text."""
    used_ranges: list[tuple[int, int]] = []
    span_entities: list[SpanEntity] = []

    for entity in entities:
        label = entity["label"]
        value = entity["text"]
        start, end = _find_available_span(text, value, used_ranges)
        if start is None or end is None:
            raise ValueError(f"Unable to resolve span for {label}:{value!r}")
        extracted = text[start:end]
        if extracted != value:
            raise ValueError(f"Offset mismatch for {label}:{value!r} -> {extracted!r}")
        span_entities.append(SpanEntity(label=label, start=start, end=end, text=value))
        used_ranges.append((start, end))

    span_entities.sort(key=lambda item: (item.start, item.end))
    _ensure_no_overlap(span_entities)
    return span_entities


def _find_available_span(
    text: str,
    value: str,
    used_ranges: list[tuple[int, int]],
) -> tuple[int | None, int | None]:
    """Find the first non-overlapping occurrence of a value in the text."""
    start_index = 0
    while True:
        start = text.find(value, start_index)
        if start == -1:
            return None, None
        end = start + len(value)
        if all(end <= used_start or start >= used_end for used_start, used_end in used_ranges):
            return start, end
        start_index = start + 1


def _ensure_no_overlap(entities: list[SpanEntity]) -> None:
    """Reject overlapping spans inside one example."""
    for previous, current in zip(entities, entities[1:]):
        if previous.end > current.start:
            raise ValueError("Overlapping spans detected after local offset resolution")


def _split_examples(examples: list[NERExample]) -> tuple[list[NERExample], list[NERExample], list[NERExample]]:
    """Split examples into train/valid/test using 80/10/10 proportions."""
    total = len(examples)
    train_end = int(total * 0.8)
    valid_end = train_end + int(total * 0.1)
    return examples[:train_end], examples[train_end:valid_end], examples[valid_end:]


def _load_existing_output(path_str: str) -> list[NERExample]:
    """Load an existing JSONL split if it exists."""
    path = Path(path_str)
    if not path.exists():
        return []
    return load_examples(path)


def _write_final_examples(path: Path, examples: list[NERExample]) -> None:
    """Write validated examples in the training JSONL format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for example in examples:
            payload = {
                "id": example.sample_id,
                "text": example.text,
                "entities": [
                    {
                        "label": entity.label,
                        "start": entity.start,
                        "end": entity.end,
                        "text": entity.text,
                    }
                    for entity in example.entities
                ],
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _write_rejections(source_path: Path, rejected: list[dict[str, Any]]) -> None:
    """Write rejected examples next to the raw batch for quick review."""
    if not rejected:
        return
    output_path = source_path.with_name(f"{source_path.stem}.rejected.jsonl")
    with output_path.open("w", encoding="utf-8") as handle:
        for payload in rejected:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _deduplicate_examples(examples: list[NERExample]) -> list[NERExample]:
    """Remove duplicate examples based on text and entity signature."""
    deduplicated: list[NERExample] = []
    seen: set[tuple[str, tuple[tuple[str, int, int, str], ...]]] = set()
    for example in examples:
        signature = (
            example.text,
            tuple((entity.label, entity.start, entity.end, entity.text) for entity in example.entities),
        )
        if signature in seen:
            continue
        seen.add(signature)
        deduplicated.append(example)
    return deduplicated


def _coverage_stats(examples: list[NERExample]) -> dict[str, int]:
    """Count how many examples contain each label."""
    coverage = {label: 0 for label in ENTITY_LABELS}
    for example in examples:
        labels = {entity.label for entity in example.entities}
        for label in labels:
            coverage[label] += 1
    return coverage


def _slugify(value: str) -> str:
    """Build a stable identifier prefix from a file stem."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug or "batch"


if __name__ == "__main__":
    main()
