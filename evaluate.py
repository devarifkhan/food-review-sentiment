"""
Evaluate a saved fine-tuned model on the held-out test set.

Usage:
    python evaluate.py
    python evaluate.py --model-dir ./saved_model
"""

import argparse

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    Trainer,
    TrainingArguments,
)

from config import Config
from data.dataset import load_food_review_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="./saved_model")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg  = Config()

    print(f"Loading model from {args.model_dir} ...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_dir)
    model     = DistilBertForSequenceClassification.from_pretrained(args.model_dir)

    _, _, test_df = load_food_review_dataset(seed=cfg.random_seed)

    def _tokenize(batch):
        return tokenizer(
            batch["text"],
            padding="max_length",
            truncation=True,
            max_length=cfg.max_length,
        )

    test_ds = Dataset.from_pandas(test_df).map(_tokenize, batched=True)
    test_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])

    trainer = Trainer(
        model=model,
        args=TrainingArguments(output_dir="/tmp/_eval", report_to="none"),
    )

    output = trainer.predict(test_ds)
    preds  = np.argmax(output.predictions, axis=1)
    labels = output.label_ids

    label_names = [cfg.id2label[i] for i in range(cfg.num_labels)]
    print("\nClassification Report")
    print("─" * 50)
    print(classification_report(labels, preds, target_names=label_names))

    print("Confusion Matrix")
    print("─" * 50)
    cm = pd.DataFrame(
        confusion_matrix(labels, preds),
        index=label_names,
        columns=label_names,
    )
    print(cm)


if __name__ == "__main__":
    main()
