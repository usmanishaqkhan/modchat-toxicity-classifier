# MODCHAT Toxicity Classifier

A four-class text toxicity classifier built for **MODCHAT**, an AI-moderated messaging application (final-year project, BS Computer Science, COMSATS University Islamabad — Abbottabad Campus, 2026).

The classifier labels each message as one of:

| Label | Meaning |
|---|---|
| `normal` | Ordinary, non-toxic message |
| `abusive` | Abusive / harassing language directed at a person |
| `swear` | Profanity without a targeted victim |
| `threat` | Threatening language |

In the full MODCHAT system (Flutter app + Firebase + Python backend), this model screens messages so harmful content can be flagged or blocked before it reaches the other person.

## Results

Evaluated on a held-out test set of **19,958 comments**:

| Metric | Score |
|---|---|
| Accuracy | **94.86%** |
| Macro F1 | **0.88** |
| Threat recall | **0.95** |
| Abusive precision | 0.70 |
| Threat precision | 0.73 |

### Honest limitations

The headline accuracy hides real weaknesses, and analysing them became the most valuable part of the project:

- **Swear ↔ abusive confusion:** 370 swear comments were misclassified as abusive. In everyday language the boundary between "swearing" and "abuse" is genuinely ambiguous — even human annotators disagree. The model inherits that label ambiguity.
- **Precision on the harmful classes is much lower than recall** (abusive 0.70, threat 0.73). The model catches most harmful content (threat recall 0.95) but over-flags benign messages, which in a real product means frustrating false positives for ordinary users.
- **Class imbalance:** harmful classes are rare compared with normal messages, so aggregate accuracy flatters the model. Macro-averaged metrics tell the truer story.

### What this taught me — trustworthy AI

A moderation model must know **when it should not be trusted**. This project led me to research interests in:

- label ambiguity in human-annotated safety datasets,
- probability calibration under class imbalance,
- selective prediction and human deferral (route low-confidence cases to a human moderator instead of auto-blocking),
- and language technology for Urdu / Roman Urdu, where moderation tools are scarce.

## Approach

- **Model:** DistilBERT (`distilbert-base-uncased`) fine-tuned for sequence classification
- **Framework:** PyTorch + Hugging Face Transformers
- **Training:** cross-entropy loss with class weighting to counter imbalance, AdamW optimiser, evaluation with per-class precision/recall/F1 and a confusion matrix

## Repository structure

```
modchat-toxicity-classifier/
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    ├── config.py      # labels, paths, hyperparameters
    ├── dataset.py     # CSV dataset + tokenisation
    ├── train.py       # fine-tuning loop with class-weighted loss
    ├── evaluate.py    # per-class metrics + confusion matrix
    └── predict.py     # single-message / batch inference
```

## Usage

```bash
pip install -r requirements.txt

# Train (expects data/train.csv and data/test.csv with columns: text,label)
python src/train.py --train-csv data/train.csv --output-dir models/modchat-distilbert

# Evaluate
python src/evaluate.py --model-dir models/modchat-distilbert --test-csv data/test.csv

# Predict
python src/predict.py --model-dir models/modchat-distilbert --text "your message here"
```

## A note on this code

This repository is a **reconstructed portfolio version** of my final-year project code, rewritten cleanly for public sharing. The original training data is not redistributed here, and no results are claimed beyond the evaluated metrics reported above from the original project. Bring your own labelled CSV in the format described and the pipeline will train end to end.

## Author

**Usman Ishaq** — [LinkedIn](https://www.linkedin.com/in/usman-ishaq-43179b255/) · usmanishaq1611@gmail.com
