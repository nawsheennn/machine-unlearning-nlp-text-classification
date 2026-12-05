import copy
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config
from data import create_few_shot_dataset, create_forget_retain_splits, load_ag_news_data
from evaluate import evaluate_by_class, evaluate_model, membership_inference_attack
from unlearning import (
    few_shot_relearning,
    gradient_ascent_unlearning,
    label_randomization_baseline,
    random_reinit_baseline,
)
from visualize import (
    plot_class_accuracies,
    plot_confidence_distributions,
    plot_confusion_matrices,
    plot_few_shot_ablation,
)


def main() -> None:
    config.set_seed(42)
    device = config.get_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    original_model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_NAME).to(device)

    train_dataset, test_dataset, label_names = load_ag_news_data(
        tokenizer,
        sample_size=config.SAMPLE_SIZE,
        max_length=config.MAX_LENGTH,
    )

    forget_class = config.FORGET_CLASS
    retain_classes = [i for i in range(len(label_names)) if i != forget_class]
    print(f"Forget class: {label_names[forget_class]} ({forget_class}) | Retain classes: {[label_names[i] for i in retain_classes]}")

    forget_train, retain_train = create_forget_retain_splits(train_dataset, forget_class)
    forget_test, retain_test = create_forget_retain_splits(test_dataset, forget_class)

    forget_train_loader = DataLoader(forget_train, batch_size=config.BATCH_SIZE, shuffle=True)
    forget_test_loader = DataLoader(forget_test, batch_size=config.BATCH_SIZE)
    retain_test_loader = DataLoader(retain_test, batch_size=config.BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE)

    # 1. Baseline
    baseline_accs = evaluate_by_class(original_model, test_loader, device, num_classes=len(label_names))
    print("\nBaseline Class Accuracies:", {label_names[k]: round(v, 4) for k, v in baseline_accs.items()})

    # 2. Gradient Ascent
    model_ga = copy.deepcopy(original_model)
    model_ga = gradient_ascent_unlearning(
        model_ga, forget_train_loader, device, num_epochs=config.GA_EPOCHS, lr=config.GA_LR
    )
    ga_accs = evaluate_by_class(model_ga, test_loader, device, num_classes=len(label_names))

    # 3. Random Reinitialization
    model_reinit = random_reinit_baseline(copy.deepcopy(original_model), device)
    reinit_accs = evaluate_by_class(model_reinit, test_loader, device, num_classes=len(label_names))

    # 4. Label Randomization
    model_rand = copy.deepcopy(original_model)
    model_rand = label_randomization_baseline(
        model_rand,
        forget_train_loader,
        device,
        num_epochs=config.SHUFFLE_EPOCHS,
        lr=config.SHUFFLE_LR,
        num_classes=len(label_names),
    )
    rand_accs = evaluate_by_class(model_rand, test_loader, device, num_classes=len(label_names))

    # 5. Few-shot relearning ablation on GA model
    few_shot_results = {}
    for n_samples in config.FEW_SHOT_SAMPLES:
        few_shot_ds = create_few_shot_dataset(retain_train, retain_classes, n_samples)
        few_shot_loader = DataLoader(few_shot_ds, batch_size=config.BATCH_SIZE, shuffle=True)

        model_ga_fs = copy.deepcopy(model_ga)
        model_ga_fs = few_shot_relearning(
            model_ga_fs, few_shot_loader, device, lr=config.FEW_SHOT_LR, num_epochs=config.FEW_SHOT_EPOCHS
        )
        fs_accs = evaluate_by_class(model_ga_fs, test_loader, device, num_classes=len(label_names))
        retain_avg = float(np.mean([fs_accs[i] for i in retain_classes]))
        few_shot_results[n_samples] = {
            "class_accs": fs_accs,
            "retain_avg": retain_avg,
            "forget_acc": fs_accs[forget_class],
        }
        print(f"Few-shot ({n_samples}/class) -> Forget: {fs_accs[forget_class]:.4f}, Retain Avg: {retain_avg:.4f}")

    # 6. Confidence comparison (using retain_test subset cleanly)
    n_comp = min(len(forget_test), len(retain_test))
    retain_comp_indices = random.sample(range(len(retain_test)), n_comp)
    retain_comp_loader = DataLoader(Subset(retain_test, retain_comp_indices), batch_size=config.BATCH_SIZE)
    forget_conf, retain_conf = membership_inference_attack(model_ga, forget_test_loader, retain_comp_loader, device)

    # 7. Visualizations
    plot_class_accuracies(
        {
            "Baseline": baseline_accs,
            "Gradient Ascent": ga_accs,
            "Random Reinit": reinit_accs,
            "Label Randomization": rand_accs,
        },
        label_names,
        forget_class,
    )
    plot_few_shot_ablation(few_shot_results, label_names)

    _, _, base_preds, true_labels, _ = evaluate_model(original_model, test_loader, device, return_predictions=True)
    _, _, ga_preds, _, _ = evaluate_model(model_ga, test_loader, device, return_predictions=True)
    plot_confusion_matrices({"Baseline": base_preds, "Gradient Ascent": ga_preds}, true_labels, label_names)
    plot_confidence_distributions(forget_conf, retain_conf)

    # 8. Summary
    print("\n=== SUMMARY ===")
    for name, accs in [
        ("Baseline", baseline_accs),
        ("Gradient Ascent", ga_accs),
        ("Random Reinit", reinit_accs),
        ("Label Randomization", rand_accs),
    ]:
        ret_avg = np.mean([accs[i] for i in retain_classes])
        print(
            f"{name:20s} | Forget ({label_names[forget_class]}): {accs[forget_class]:.4f} "
            f"| Retain Avg: {ret_avg:.4f} (Δ {ret_avg - np.mean([baseline_accs[i] for i in retain_classes]):+.4f})"
        )

    print("\nFew-Shot Relearning Results:")
    for n_samples in config.FEW_SHOT_SAMPLES:
        result = few_shot_results[n_samples]
        print(
            f"  {n_samples:2d} samples/class: "
            f"Forget={result['forget_acc']:.4f}, Retain Avg={result['retain_avg']:.4f}"
        )

    print("\n" + "=" * 80)
    print("Pipeline completed successfully!")
    print("=" * 80)

if __name__ == "__main__":
    main()
