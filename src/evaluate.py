from collections import defaultdict
from typing import Dict, List, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    return_predictions: bool = False,
) -> Union[Tuple[float, float], Tuple[float, float, List[int], List[int], np.ndarray]]:
    """Compute average cross-entropy loss and overall accuracy."""
    model.eval()
    total_loss = 0.0
    all_predictions: List[int] = []
    all_labels: List[int] = []
    all_logits: List[np.ndarray] = []
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            preds = torch.argmax(outputs.logits, dim=-1)

            total_loss += loss.item()
            all_predictions.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())
            all_logits.append(outputs.logits.cpu().numpy())

    avg_loss = total_loss / max(len(dataloader), 1)
    accuracy = float(np.mean(np.array(all_predictions) == np.array(all_labels)))

    if return_predictions:
        logits_array = np.vstack(all_logits) if all_logits else np.empty((0, 4))
        return avg_loss, accuracy, all_predictions, all_labels, logits_array
    return avg_loss, accuracy


def evaluate_by_class(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    num_classes: int = 4,
) -> Dict[int, float]:
    """Compute per-class accuracy."""
    model.eval()
    class_correct = defaultdict(int)
    class_total = defaultdict(int)

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Class-wise eval", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1)

            for pred, label in zip(preds, labels):
                lbl = int(label.item())
                class_total[lbl] += 1
                if int(pred.item()) == lbl:
                    class_correct[lbl] += 1

    return {
        i: (class_correct[i] / class_total[i]) if class_total[i] > 0 else 0.0
        for i in range(num_classes)
    }


def membership_inference_attack(
    model: nn.Module,
    forget_loader: DataLoader,
    retain_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compare max-softmax confidence between forget and retain evaluation loaders."""
    model.eval()

    def get_confidences(loader: DataLoader) -> np.ndarray:
        scores = []
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                probs = torch.softmax(outputs.logits, dim=-1)
                max_probs = torch.max(probs, dim=-1)[0]
                scores.extend(max_probs.cpu().numpy().tolist())
        return np.array(scores, dtype=np.float32)

    forget_conf = get_confidences(forget_loader)
    retain_conf = get_confidences(retain_loader)

    print(f"Forget set confidence: {forget_conf.mean():.4f} ± {forget_conf.std():.4f}")
    print(f"Retain set confidence: {retain_conf.mean():.4f} ± {retain_conf.std():.4f}")
    print(f"Mean confidence gap:   {forget_conf.mean() - retain_conf.mean():+.4f}")
    return forget_conf, retain_conf
