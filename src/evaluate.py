"""Evaluate a trained model: per-class metrics and confusion matrix.

Accuracy alone is misleading under class imbalance, so this reports
macro F1 and per-class precision/recall — the numbers that exposed the
swear/abusive confusion and low harmful-class precision in the original
project.

Usage:
    python src/evaluate.py --model-dir models/modchat-distilbert \
        --test-csv data/test.csv
"""

import argparse

import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABELS
from dataset import ToxicityDataset


def evaluate(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir
    ).to(device)
    model.eval()

    dataset = ToxicityDataset(args.test_csv, tokenizer)
    loader = DataLoader(dataset, batch_size=64)

    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            predictions = model(**batch).logits.argmax(dim=-1).cpu()
            y_true.extend(labels.tolist())
            y_pred.extend(predictions.tolist())

    print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
    print("Confusion matrix (rows = true, columns = predicted)")
    print(f"Labels: {LABELS}")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--test-csv", required=True)
    evaluate(parser.parse_args())
