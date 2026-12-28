"""Validate final NER JSONL annotation files used for fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_utils import ENTITY_LABELS
from data_utils import load_examples


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for annotation validation."""
    parser = argparse.ArgumentParser(description="Validate NER annotation JSONL files.")
    parser.add_argument("paths", nargs="+", help="JSONL files to validate.")
    return parser.parse_args()


def main() -> None:
    """Load annotation files, validate structure, and print coverage stats."""
    args = parse_args()
    summary: dict[str, dict[str, int]] = {}

    for path_str in args.paths:
        path = Path(path_str)
        examples = load_examples(path)
        coverage = {label: 0 for label in ENTITY_LABELS}
        for example in examples:
            labels = {entity.label for entity in example.entities}
            for label in labels:
                coverage[label] += 1
        summary[str(path)] = {"examples": len(examples), **coverage}

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
