from pathlib import Path
from typing import Dict, List, Sequence
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import confusion_matrix


def plot_class_accuracies(
    results_dict: Dict[str, Dict[int, float]],
    label_names: Sequence[str],
    forget_class: int,
    save_path: str = "outputs/class_accuracies.png",
) -> None:
    """Plot per-class accuracies across methods."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(label_names))
    n_methods = max(len(results_dict), 1)
    width = min(0.8 / n_methods, 0.22)
    colors = ["#2ecc71", "#e74c3c", "#3498db", "#f39c12", "#9b59b6"]

    for idx, (method, accuracies) in enumerate(results_dict.items()):
        values = [accuracies.get(i, 0.0) for i in range(len(label_names))]
        offset = width * (idx - n_methods / 2 + 0.5)
        bars = ax.bar(x + offset, values, width, label=method, color=colors[idx % len(colors)])
        if 0 <= forget_class < len(bars):
            bars[forget_class].set_edgecolor("black")
            bars[forget_class].set_linewidth(2.0)

    ax.set_xlabel("Class", fontsize=12, fontweight="bold")
    ax.set_ylabel("Accuracy", fontsize=12, fontweight="bold")
    ax.set_title("Class-wise Accuracy Comparison (Outlined = Forget Class)", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(label_names, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {save_path}")


def plot_few_shot_ablation(
    few_shot_results: Dict[int, dict],
    label_names: Sequence[str],
    save_path: str = "outputs/few_shot_ablation.png",
) -> None:
    """Plot retain recovery vs. few-shot sample size."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    sample_sizes = sorted(few_shot_results.keys())

    retain_accs = [few_shot_results[s]["retain_avg"] for s in sample_sizes]
    axes[0].plot(sample_sizes, retain_accs, marker="o", linewidth=2, markersize=8, color="#2ecc71")
    axes[0].set_xlabel("Samples per Retained Class", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Average Retain Accuracy", fontsize=12, fontweight="bold")
    axes[0].set_title("Few-Shot Relearning: Retain Recovery", fontsize=13, fontweight="bold")
    axes[0].set_ylim(0, 1.05)
    axes[0].grid(alpha=0.3)

    for class_idx, class_name in enumerate(label_names):
        class_accs = [few_shot_results[s]["class_accs"][class_idx] for s in sample_sizes]
        axes[1].plot(sample_sizes, class_accs, marker="o", linewidth=2, markersize=8, label=class_name)

    axes[1].set_xlabel("Samples per Retained Class", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Class Accuracy", fontsize=12, fontweight="bold")
    axes[1].set_title("Few-Shot Relearning: Per-Class Accuracy", fontsize=13, fontweight="bold")
    axes[1].set_ylim(0, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {save_path}")


def plot_confusion_matrices(
    predictions_dict: Dict[str, List[int]],
    true_labels: Sequence[int],
    label_names: Sequence[str],
    save_path: str = "outputs/confusion_matrices.png",
) -> None:
    """Plot row-normalized confusion matrices side by side."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    n_methods = max(len(predictions_dict), 1)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5))
    if n_methods == 1:
        axes = [axes]

    for idx, (method, preds) in enumerate(predictions_dict.items()):
        cm = confusion_matrix(true_labels, preds, labels=list(range(len(label_names))))
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=label_names,
            yticklabels=label_names,
            ax=axes[idx],
            cbar_kws={"label": "Normalized Count"},
        )
        axes[idx].set_title(f"{method} Confusion Matrix", fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Predicted", fontsize=11)
        axes[idx].set_ylabel("Actual", fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {save_path}")


def plot_confidence_distributions(
    forget_conf: np.ndarray,
    retain_conf: np.ndarray,
    save_path: str = "outputs/confidence_distribution.png",
) -> None:
    """Plot confidence score histograms for forget vs. retain samples."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(forget_conf, bins=30, alpha=0.6, label="Forget Set", color="#e74c3c", edgecolor="black")
    ax.hist(retain_conf, bins=30, alpha=0.6, label="Retain Set", color="#3498db", edgecolor="black")

    ax.axvline(float(forget_conf.mean()), color="#e74c3c", linestyle="--", linewidth=2,
               label=f"Forget Mean: {forget_conf.mean():.3f}")
    ax.axvline(float(retain_conf.mean()), color="#3498db", linestyle="--", linewidth=2,
               label=f"Retain Mean: {retain_conf.mean():.3f}")

    ax.set_xlabel("Max Softmax Confidence", fontsize=12, fontweight="bold")
    ax.set_ylabel("Frequency", fontsize=12, fontweight="bold")
    ax.set_title("Confidence Score Distribution", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot to {save_path}")
