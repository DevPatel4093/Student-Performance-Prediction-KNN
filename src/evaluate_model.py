"""Evaluation and artifact-plot helpers."""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support


def calculate_metrics(y_true, y_pred, classes=None) -> dict:
    """Return overall and per-class metrics appropriate for imbalanced targets."""
    labels = classes if classes is not None else sorted(set(y_true) | set(y_pred))
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)), "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro_precision), "recall_macro": float(macro_recall), "f1_macro": float(macro_f1),
        "precision_weighted": float(weighted_precision), "recall_weighted": float(weighted_recall), "f1_weighted": float(weighted_f1),
        "per_class": {str(label): {"precision": float(p), "recall": float(r), "f1": float(score), "support": int(count)}
                      for label, p, r, score, count in zip(labels, precision, recall, f1, support)},
    }


def save_evaluation_artifacts(y_true, y_pred, classes, outputs_dir: str | Path, prefix: str = "") -> None:
    destination = Path(outputs_dir); destination.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, labels=classes, zero_division=0)
    suffix = f"{prefix}_" if prefix else ""
    (destination / f"{suffix}classification_report.txt").write_text(report, encoding="utf-8")
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax)
    ax.set(xlabel="Predicted Grade", ylabel="Actual Grade", title=f"{prefix.title() + ' ' if prefix else ''}KNN Confusion Matrix")
    fig.tight_layout(); fig.savefig(destination / f"{suffix}confusion_matrix.png", dpi=160); plt.close(fig)
