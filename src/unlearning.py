import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def gradient_ascent_unlearning(
    model: nn.Module,
    forget_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 3,
    lr: float = 1e-6,
) -> nn.Module:
    """Maximize cross-entropy loss on the forget set to degrade forget-class accuracy."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in tqdm(forget_loader, desc=f"GA Epoch {epoch + 1}/{num_epochs}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)

            # Ascend loss on forget examples
            (-loss).backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"GA Epoch {epoch + 1}: Avg CE Loss = {total_loss / len(forget_loader):.4f}")

    return model


def gradient_ascent_with_kl(
    model: nn.Module,
    original_model: nn.Module,
    forget_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 5,
    lr: float = 5e-5,
    kl_weight: float = 1.0,
) -> nn.Module:
    """Gradient ascent regularized by output-distribution KL divergence to the original model."""
    model.train()
    original_model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    ce_criterion = nn.CrossEntropyLoss()
    kl_criterion = nn.KLDivLoss(reduction="batchmean")

    for epoch in range(num_epochs):
        for batch in tqdm(forget_loader, desc=f"GA+KL Epoch {epoch + 1}/{num_epochs}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            with torch.no_grad():
                orig_outputs = original_model(input_ids=input_ids, attention_mask=attention_mask)

            ascent_loss = ce_criterion(outputs.logits, labels)
            kl_loss = kl_criterion(
                torch.log_softmax(outputs.logits, dim=-1),
                torch.softmax(orig_outputs.logits, dim=-1),
            )

            total_loss = -ascent_loss + kl_weight * kl_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    return model


def random_reinit_baseline(model: nn.Module, device: torch.device) -> nn.Module:
    """Randomly reinitialize the sequence classification head."""
    if hasattr(model, "classifier"):
        model.classifier = nn.Linear(
            model.classifier.in_features,
            model.classifier.out_features,
        ).to(device)
    print("Classification head randomly reinitialized.")
    return model


def label_randomization_baseline(
    model: nn.Module,
    forget_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 5,
    lr: float = 5e-5,
    num_classes: int = 4,
) -> nn.Module:
    """Fine-tune forget-class samples against uniformly random class labels."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in tqdm(forget_loader, desc=f"LabelRand Epoch {epoch + 1}/{num_epochs}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            random_labels = torch.randint(0, num_classes, (batch["labels"].size(0),), device=device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, random_labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"LabelRand Epoch {epoch + 1}: Avg Loss = {total_loss / len(forget_loader):.4f}")

    return model


def few_shot_relearning(
    model: nn.Module,
    retain_loader: DataLoader,
    device: torch.device,
    lr: float = 5e-5,
    num_epochs: int = 3,
) -> nn.Module:
    """Fine-tune on a small retain subset to recover retained-class accuracy."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        total_loss = 0.0
        for batch in tqdm(retain_loader, desc=f"FewShot Epoch {epoch + 1}/{num_epochs}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(outputs.logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"FewShot Epoch {epoch + 1}: Avg Loss = {total_loss / len(retain_loader):.4f}")

    return model
