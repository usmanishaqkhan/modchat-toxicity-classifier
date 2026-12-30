"""Fine-tune DistilBERT for four-class toxicity classification.

Class-weighted cross-entropy is used because harmful classes (especially
`threat`) are rare next to `normal` messages; without weighting the model
learns to favour the majority class and macro F1 suffers.

Usage:
    python src/train.py --train-csv data/train.csv \
        --output-dir models/modchat-distilbert
"""

import argparse
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import (
    BASE_MODEL,
    BATCH_SIZE,
    EPOCHS,
    ID_TO_LABEL,
    LABELS,
    LABEL_TO_ID,
    LEARNING_RATE,
    RANDOM_SEED,
    WARMUP_RATIO,
    WEIGHT_DECAY,
)
from dataset import ToxicityDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def class_weights(counts: list[int], device: torch.device) -> torch.Tensor:
    """Inverse-frequency weights, normalised to mean 1."""
    total = sum(counts)
    weights = [total / (len(counts) * max(c, 1)) for c in counts]
    tensor = torch.tensor(weights, dtype=torch.float, device=device)
    return tensor / tensor.mean()


def train(args: argparse.Namespace) -> None:
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    dataset = ToxicityDataset(args.train_csv, tokenizer)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    print(f"{len(dataset)} training examples, class counts: "
          f"{dict(zip(LABELS, dataset.class_counts()))}")

    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    ).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    total_steps = len(loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimiser, int(total_steps * WARMUP_RATIO), total_steps
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights(dataset.class_counts(), device)
    )

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            loss = criterion(logits, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            optimiser.zero_grad()
            running_loss += loss.item()
        print(f"Epoch {epoch + 1}/{EPOCHS} - loss {running_loss / len(loader):.4f}")

    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved model to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--output-dir", default="models/modchat-distilbert")
    train(parser.parse_args())
