"""Evaluate a fine-tuned French NER model on held-out JSONL annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoModelForTokenClassification
from transformers import AutoTokenizer
from transformers import DataCollatorForTokenClassification
from transformers import Trainer
from transformers import TrainingArguments

from data_utils import build_dataset
from data_utils import compute_token_metrics
from data_utils import label_maps
from data_utils import load_examples


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned CamemBERT NER model.")
    parser.add_argument("--model-dir", default="services/nlp-service/models/camembert-ner-ft")
    parser.add_argument("--data-file", default="data/ner/test.jsonl")
    parser.add_argument("--max-length", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    """Run evaluation and print JSON metrics."""
    args = parse_args()
    model_dir = Path(args.model_dir)

    _, id_to_label = label_maps()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)

    examples = load_examples(args.data_file)
    dataset = build_dataset(tokenizer, examples, args.max_length)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(model_dir / "eval_tmp"),
            report_to=[],
            per_device_eval_batch_size=4,
        ),
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
    )

    predictions = trainer.predict(dataset)
    predicted_ids = np.argmax(predictions.predictions, axis=-1)
    metrics = compute_token_metrics(predicted_ids, predictions.label_ids, id_to_label)
    metrics["samples"] = len(examples)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
