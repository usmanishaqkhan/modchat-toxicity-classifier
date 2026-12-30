"""Dataset loading and tokenisation.

Expects a CSV with two columns:
    text  - the raw message/comment
    label - one of: normal, abusive, swear, threat
"""

import pandas as pd
import torch
from torch.utils.data import Dataset

from config import LABEL_TO_ID, MAX_LENGTH


class ToxicityDataset(Dataset):
    def __init__(self, csv_path: str, tokenizer):
        frame = pd.read_csv(csv_path).dropna(subset=["text", "label"])
        unknown = set(frame["label"].unique()) - set(LABEL_TO_ID)
        if unknown:
            raise ValueError(f"Unknown labels in {csv_path}: {unknown}")
        self.texts = frame["text"].astype(str).tolist()
        self.labels = [LABEL_TO_ID[label] for label in frame["label"]]
        self.tokenizer = tokenizer

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }

    def class_counts(self) -> list[int]:
        counts = [0] * len(LABEL_TO_ID)
        for label in self.labels:
            counts[label] += 1
        return counts
