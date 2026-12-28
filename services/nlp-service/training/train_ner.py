"""Fine-tune CamemBERT for French partnership-offer NER."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from data_utils import build_dataset
from data_utils import compute_token_metrics
from data_utils import label_maps
from data_utils import load_examples


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for training."""
    parser = argparse.ArgumentParser(description="Fine-tune CamemBERT for French partnership NER.")
    parser.add_argument("--train-file", default="data/ner/train.jsonl")
    parser.add_argument("--valid-file", default="data/ner/valid.jsonl")
    parser.add_argument("--test-file", default="data/ner/test.jsonl")
    parser.add_argument("--output-dir", default="services/nlp-service/models/camembert-ner-ft")
    parser.add_argument("--model-name", default="Jean-Baptiste/camembert-ner")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Run fine-tuning on the local JSONL dataset."""
    args = parse_args()
    _set_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build one deterministic BIO label space shared by training, validation,
    # and later inference-time evaluation so the model head stays aligned with
    # the dataset schema we prepared in data/ner/*.jsonl.
    label_to_id, id_to_label = label_maps()
    tokenizer = _load_fast_tokenizer(args.model_name)

    # Load the accepted JSONL examples only. At this stage the import pipeline
    # has already filtered malformed raw generations, resolved character spans,
    # and guaranteed that entity texts match the source text exactly.
    train_examples = load_examples(args.train_file)
    valid_examples = load_examples(args.valid_file)
    test_examples = load_examples(args.test_file)

    # Convert character-span annotations into token classification examples.
    # This is the key adaptation layer between our human/LLM-generated JSONL
    # format and CamemBERT's token-level BIO supervision.
    train_dataset = build_dataset(tokenizer, train_examples, args.max_length)
    valid_dataset = build_dataset(tokenizer, valid_examples, args.max_length)
    test_dataset = build_dataset(tokenizer, test_examples, args.max_length)

    # Start from the agreed base checkpoint and replace/configure the token
    # classification head so it predicts exactly our BIO label inventory.
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(label_to_id),
        id2label=id_to_label,
        label2id=label_to_id,
        ignore_mismatched_sizes=True,
    )

    # TrainingArguments controls the experiment policy:
    # - evaluate and save every epoch
    # - keep the best checkpoint according to micro-F1
    # - stay local with no external reporting service
    # These defaults are conservative and fit our current CPU-oriented setup.
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_micro",
        greater_is_better=True,
        report_to=[],
        seed=args.seed,
    )

    # Trainer wires together the model, tokenized datasets, dynamic padding,
    # and our custom metric function. The metric callback converts raw logits
    # into predicted BIO tags and then computes token-level precision/recall/F1.
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=lambda prediction_output: _trainer_metrics(prediction_output, id_to_label),
    )

    # 1. Fine-tune on train
    # 2. Keep the best validation checkpoint
    # 3. Persist both model weights and tokenizer files for later evaluation
    #    and for loading the fine-tuned model in a future NER runtime upgrade.
    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    # Evaluate once more on validation and then on the held-out test split so
    # we can compare "model selection" metrics vs. "final generalization" metrics.
    valid_metrics = trainer.evaluate(eval_dataset=valid_dataset)
    test_metrics = trainer.evaluate(eval_dataset=test_dataset, metric_key_prefix="test")

    # Persist an experiment summary next to the model artifacts. This gives us a
    # lightweight training record without introducing MLflow or another tracking
    # dependency yet.
    metadata = {
        "base_model": args.model_name,
        "train_file": args.train_file,
        "valid_file": args.valid_file,
        "test_file": args.test_file,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "train_samples": len(train_examples),
        "valid_samples": len(valid_examples),
        "test_samples": len(test_examples),
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
    }
    (output_dir / "training_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(json.dumps(metadata, indent=2))


def _trainer_metrics(prediction_output: Any, id_to_label: dict[int, str]) -> dict[str, float]:
    """Convert raw trainer predictions into token-level metrics."""
    # HuggingFace returns per-token logits; we take the argmax class for each
    # token and then delegate the actual metric computation to data_utils.
    predictions = np.argmax(prediction_output.predictions, axis=-1)
    return compute_token_metrics(predictions, prediction_output.label_ids, id_to_label)


def _load_fast_tokenizer(model_name: str) -> Any:
    """Load a tokenizer that supports offset mappings for span alignment."""
    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception as exc:
        # A fast tokenizer is required because our training dataset starts from
        # character spans and must be aligned back onto token offsets correctly.
        raise RuntimeError(
            "Unable to load a fast tokenizer for fine-tuning. "
            "Install `sentencepiece` in the active virtual environment."
        ) from exc


def _set_seed(seed: int) -> None:
    """Seed local RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)


if __name__ == "__main__":
    main()
