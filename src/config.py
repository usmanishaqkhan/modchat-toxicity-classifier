"""Shared configuration for the MODCHAT toxicity classifier."""

LABELS = ["normal", "abusive", "swear", "threat"]
LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}
ID_TO_LABEL = {idx: label for label, idx in LABEL_TO_ID.items()}

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 128

# Training hyperparameters (portfolio reconstruction of the FYP setup)
LEARNING_RATE = 2e-5
BATCH_SIZE = 32
EPOCHS = 3
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
RANDOM_SEED = 42
