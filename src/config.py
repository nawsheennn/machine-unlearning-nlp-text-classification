import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return available compute device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


MODEL_NAME = "MuntasirHossain/distilbert-finetuned-ag-news"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
FORGET_CLASS = 1  # Sports
BATCH_SIZE = 32
MAX_LENGTH = 128
SAMPLE_SIZE = 10000  # Set to None for full AG News dataset

GA_EPOCHS = 3
GA_LR = 1e-6

KL_EPOCHS = 5
KL_LR = 5e-5
KL_WEIGHT = 1.0

SHUFFLE_EPOCHS = 5
SHUFFLE_LR = 5e-5

FEW_SHOT_EPOCHS = 3
FEW_SHOT_LR = 5e-5
FEW_SHOT_SAMPLES = [5, 10, 20, 50]
