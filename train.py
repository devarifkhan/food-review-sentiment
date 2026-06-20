"""
Fine-tune DistilBERT for food-review sentiment classification.

Tracks every experiment with MLflow — run `mlflow ui` to browse results.

Usage:
    python train.py
    python train.py --epochs 5 --lr 3e-5 --batch-size 32
    MLFLOW_TRACKING_URI=http://localhost:5000 python train.py
"""

import argparse

import mlflow
import mlflow.pytorch
import numpy as np
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import Config
from data.dataset import load_food_review_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune DistilBERT on food-review sentiment")
    p.add_argument("--epochs",     type=int,   default=None, help="Override config epochs")
    p.add_argument("--lr",         type=float, default=None, help="Override learning rate")
    p.add_argument("--batch-size", type=int,   default=None, help="Override batch size")
    return p.parse_args()


def compute_metrics(eval_pred) -> dict:
    preds  = np.argmax(eval_pred.predictions, axis=1)
    labels = eval_pred.label_ids
    return {
        "accuracy":    accuracy_score(labels, preds),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def tokenize_batch(batch: dict, tokenizer, max_length: int) -> dict:
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


def main() -> None:
    args = parse_args()
    cfg  = Config()
    if args.epochs:
        cfg.num_epochs = args.epochs
    if args.lr:
        cfg.learning_rate = args.lr
    if args.batch_size:
        cfg.batch_size = args.batch_size

    mlflow.set_experiment("food-review-sentiment")

    with mlflow.start_run():
        mlflow.log_params({
            "model":       cfg.model_name,
            "epochs":      cfg.num_epochs,
            "batch_size":  cfg.batch_size,
            "lr":          cfg.learning_rate,
            "max_length":  cfg.max_length,
            "num_labels":  cfg.num_labels,
            "seed":        cfg.random_seed,
        })

        print(f"Loading tokenizer and model ({cfg.model_name})...")
        tokenizer = DistilBertTokenizerFast.from_pretrained(cfg.model_name)
        model     = DistilBertForSequenceClassification.from_pretrained(
            cfg.model_name,
            num_labels=cfg.num_labels,
            id2label=cfg.id2label,
            label2id=cfg.label2id,
        )

        print("Building dataset splits...")
        train_df, val_df, test_df = load_food_review_dataset(seed=cfg.random_seed)
        print(f"  Train {len(train_df)} | Val {len(val_df)} | Test {len(test_df)}")
        mlflow.log_params({
            "n_train": len(train_df),
            "n_val":   len(val_df),
            "n_test":  len(test_df),
        })

        def _tokenize(batch):
            return tokenize_batch(batch, tokenizer, cfg.max_length)

        train_ds = Dataset.from_pandas(train_df).map(_tokenize, batched=True)
        val_ds   = Dataset.from_pandas(val_df).map(_tokenize,   batched=True)
        test_ds  = Dataset.from_pandas(test_df).map(_tokenize,  batched=True)

        cols = ["input_ids", "attention_mask", "label"]
        for ds in (train_ds, val_ds, test_ds):
            ds.set_format("torch", columns=cols)

        training_args = TrainingArguments(
            output_dir=cfg.output_dir,
            num_train_epochs=cfg.num_epochs,
            per_device_train_batch_size=cfg.batch_size,
            per_device_eval_batch_size=cfg.batch_size,
            learning_rate=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_weighted",
            greater_is_better=True,
            logging_dir="./logs",
            logging_steps=10,
            report_to="none",
            seed=cfg.random_seed,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        )

        print("\nTraining...")
        train_result = trainer.train()
        mlflow.log_metrics({
            "train_loss":             train_result.training_loss,
            "train_samples_per_sec":  train_result.metrics.get("train_samples_per_second", 0),
            "train_runtime_sec":      train_result.metrics.get("train_runtime", 0),
        })

        print("Evaluating on test set...")
        test_results = trainer.evaluate(test_ds)
        mlflow.log_metrics({
            "test_accuracy": test_results["eval_accuracy"],
            "test_f1":       test_results["eval_f1_weighted"],
            "test_loss":     test_results["eval_loss"],
        })
        print(f"  Accuracy : {test_results['eval_accuracy']:.4f}")
        print(f"  F1 (wt.) : {test_results['eval_f1_weighted']:.4f}")

        print(f"\nSaving model to {cfg.output_dir}...")
        trainer.save_model(cfg.output_dir)
        tokenizer.save_pretrained(cfg.output_dir)
        mlflow.pytorch.log_model(trainer.model, "model")
        mlflow.log_artifacts(cfg.output_dir, "tokenizer")

        run_id = mlflow.active_run().info.run_id
        print(f"\nMLflow run  : {run_id}")
        print("View runs   : mlflow ui")


if __name__ == "__main__":
    main()
