from collections import defaultdict
import random
from typing import List, Optional, Sequence, Tuple
from datasets import load_dataset
import numpy as np
import torch
from torch.utils.data import Dataset, Subset


class AGNewsDataset(Dataset):
    """PyTorch Dataset wrapper for AG News text classification."""

    def __init__(self, texts: Sequence[str], labels: Sequence[int], tokenizer, max_length: int = 128):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoding = self.tokenizer(
            str(self.texts[idx]),
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def load_ag_news_data(
    tokenizer,
    sample_size: Optional[int] = None,
    max_length: int = 128,
) -> Tuple[AGNewsDataset, AGNewsDataset, List[str]]:
    """Load AG News train and test splits."""
    dataset = load_dataset("ag_news")
    label_names = ["World", "Sports", "Business", "Sci/Tech"]

    if sample_size is not None:
        train_indices = random.sample(range(len(dataset["train"])), min(sample_size, len(dataset["train"])))
        test_indices = random.sample(range(len(dataset["test"])), min(sample_size // 4, len(dataset["test"])))
        train_data = dataset["train"].select(train_indices)
        test_data = dataset["test"].select(test_indices)
    else:
        train_data = dataset["train"]
        test_data = dataset["test"]

    train_dataset = AGNewsDataset(train_data["text"], train_data["label"], tokenizer, max_length=max_length)
    test_dataset = AGNewsDataset(test_data["text"], test_data["label"], tokenizer, max_length=max_length)

    print(f"Train samples: {len(train_dataset)} | Test samples: {len(test_dataset)}")
    print(f"Train label distribution: {np.bincount(train_data['label'])}")
    return train_dataset, test_dataset, label_names


def _get_dataset_labels(dataset: Dataset) -> List[int]:
    """Read labels without triggering tokenization."""
    if isinstance(dataset, Subset):
        parent_labels = _get_dataset_labels(dataset.dataset)
        return [parent_labels[i] for i in dataset.indices]
    return [int(x) for x in dataset.labels]


def create_forget_retain_splits(
    dataset: AGNewsDataset,
    forget_class: int,
    num_samples: Optional[int] = None,
) -> Tuple[Subset, Subset]:
    """Split a dataset into forget and retain subsets by class label."""
    labels = _get_dataset_labels(dataset)
    forget_indices = [idx for idx, label in enumerate(labels) if label == forget_class]
    retain_indices = [idx for idx, label in enumerate(labels) if label != forget_class]

    if num_samples is not None:
        forget_indices = random.sample(forget_indices, min(num_samples, len(forget_indices)))
        retain_indices = random.sample(retain_indices, min(num_samples * 3, len(retain_indices)))

    return Subset(dataset, forget_indices), Subset(dataset, retain_indices)


def create_few_shot_dataset(
    dataset: Dataset,
    retain_classes: Sequence[int],
    samples_per_class: int,
) -> Subset:
    """Sample a balanced few-shot subset across retained classes."""
    labels = _get_dataset_labels(dataset)
    class_indices = defaultdict(list)
    for idx, label in enumerate(labels):
        if label in retain_classes:
            class_indices[label].append(idx)

    few_shot_indices = []
    for label in retain_classes:
        sampled = random.sample(class_indices[label], min(samples_per_class, len(class_indices[label])))
        few_shot_indices.extend(sampled)

    return Subset(dataset, few_shot_indices)
