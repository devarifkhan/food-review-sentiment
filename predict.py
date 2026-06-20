"""
Run sentiment inference on a new food-review string.

Usage:
    python predict.py "The biryani was absolutely amazing!"
    python predict.py --model-dir ./saved_model "This pizza was cold and tasteless."
"""

import argparse

import torch
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

from config import Config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("text", type=str, help="Food review text to classify")
    p.add_argument("--model-dir", default="./saved_model")
    return p.parse_args()


def predict(text: str, model, tokenizer, cfg: Config, device: str = "cpu") -> dict:
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=cfg.max_length,
    ).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(**inputs).logits
        probs  = torch.softmax(logits, dim=-1).squeeze().cpu()

    pred_id = int(probs.argmax())
    return {
        "label":      cfg.id2label[pred_id],
        "confidence": round(float(probs[pred_id]), 4),
        "scores": {
            cfg.id2label[i]: round(float(p), 4)
            for i, p in enumerate(probs)
        },
    }


def main() -> None:
    args   = parse_args()
    cfg    = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model from {args.model_dir} ...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(args.model_dir)
    model     = DistilBertForSequenceClassification.from_pretrained(args.model_dir).to(device)

    result = predict(args.text, model, tokenizer, cfg, device)

    print(f"\nText       : {args.text}")
    print(f"Sentiment  : {result['label'].upper()}")
    print(f"Confidence : {result['confidence']:.1%}")
    print(f"Scores     : {result['scores']}")


if __name__ == "__main__":
    main()
