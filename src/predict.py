"""Run inference on a single message or a file of messages.

Returns the predicted label plus the full probability distribution.
In a moderation setting the probabilities matter as much as the label:
low-confidence predictions should be deferred to a human moderator
rather than auto-blocked (selective prediction).

Usage:
    python src/predict.py --model-dir models/modchat-distilbert \
        --text "your message here"
"""

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABELS, MAX_LENGTH


class ToxicityClassifier:
    def __init__(self, model_dir: str, confidence_threshold: float = 0.70):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir
        ).to(self.device)
        self.model.eval()
        self.confidence_threshold = confidence_threshold

    def predict(self, text: str) -> dict:
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            probabilities = torch.softmax(
                self.model(**encoding).logits, dim=-1
            ).cpu()[0]

        best = int(probabilities.argmax())
        confidence = float(probabilities[best])
        return {
            "label": LABELS[best],
            "confidence": round(confidence, 4),
            "probabilities": {
                label: round(float(p), 4)
                for label, p in zip(LABELS, probabilities)
            },
            # Below the threshold, don't auto-act: send to a human.
            "needs_human_review": confidence < self.confidence_threshold,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    classifier = ToxicityClassifier(args.model_dir)
    result = classifier.predict(args.text)
    print(result)
