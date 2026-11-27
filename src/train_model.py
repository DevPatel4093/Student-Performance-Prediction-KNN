"""Train and compare leak-safe original and training-balanced KNN models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.metrics import make_scorer, f1_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .data_preprocessing import FEATURES, LEAKAGE_COLUMNS, TARGET, build_preprocessor, clean_model_data, load_dataset, validation_summary
from .evaluate_model import calculate_metrics, save_evaluation_artifacts


def make_pipeline(k: int, weights: str, p: int, oversample: bool = False):
    """Create a train-only preprocessing and optional oversampling KNN pipeline."""
    steps = [("preprocessor", build_preprocessor())]
    if oversample:
        steps.append(("sampler", RandomOverSampler(random_state=42)))
        return ImbPipeline(steps + [("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, metric="minkowski", p=p))])
    return Pipeline(steps + [("knn", KNeighborsClassifier(n_neighbors=k, weights=weights, metric="minkowski", p=p))])


def tune_knn(X_train, y_train, oversample: bool) -> tuple[dict, list[dict]]:
    """Choose by macro F1, using balanced accuracy as the tie-breaker."""
    cv = StratifiedKFold(n_splits=min(5, int(y_train.value_counts().min())), shuffle=True, random_state=42)
    scoring = {
        "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
        "balanced_accuracy": make_scorer(balanced_accuracy_score),
        "weighted_f1": make_scorer(f1_score, average="weighted", zero_division=0),
        "accuracy": "accuracy",
    }
    rows: list[dict] = []
    for k in range(1, 31):
        for weights in ("uniform", "distance"):
            for p in (1, 2):
                result = cross_validate(make_pipeline(k, weights, p, oversample), X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
                rows.append({"k": k, "weights": weights, "p": p, "macro_f1": float(result["test_macro_f1"].mean()), "balanced_accuracy": float(result["test_balanced_accuracy"].mean()), "weighted_f1": float(result["test_weighted_f1"].mean()), "accuracy": float(result["test_accuracy"].mean())})
    best = max(rows, key=lambda row: (row["macro_f1"], row["balanced_accuracy"], row["weighted_f1"], row["accuracy"]))
    return best, rows


def _save_exploratory_plots(data: pd.DataFrame, outputs: Path) -> None:
    counts = data[TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4)); sns.barplot(x=counts.index, y=counts.values, ax=ax, color="#2563eb")
    ax.set(title="Grade Distribution (Original Dataset)", xlabel="Grade", ylabel="Number of Students")
    fig.tight_layout(); fig.savefig(outputs / "grade_distribution.png", dpi=160); plt.close(fig)
    numeric = [c for c in FEATURES if c not in ("Gender", "Department")]
    fig, ax = plt.subplots(figsize=(10, 7)); sns.heatmap(data[numeric].corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap"); fig.tight_layout(); fig.savefig(outputs / "feature_correlation_heatmap.png", dpi=160); plt.close(fig)


def _save_tuning_plot(results: list[dict], selected: dict, outputs: Path) -> None:
    frame = pd.DataFrame(results)
    fig, ax = plt.subplots(figsize=(10, 5))
    for (weights, p), group in frame.groupby(["weights", "p"]):
        ax.plot(group["k"], group["macro_f1"], marker="o", markersize=3, label=f"{weights}, p={p}")
    ax.scatter(selected["k"], selected["macro_f1"], color="#dc2626", s=70, zorder=5, label="Selected KNN")
    ax.set(title="Selected KNN: K vs Cross-Validation Macro F1", xlabel="K value", ylabel="Macro F1")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(outputs / "k_value_accuracy.png", dpi=160); plt.close(fig)


def _model_summary(config: dict, metrics: dict, oversampling_used: bool) -> dict:
    return {"configuration": {**config, "metric": "minkowski", "distance_weighting": config["weights"] == "distance", "training_oversampling": oversampling_used}, "metrics": metrics}


def train_project(dataset_path: str | Path, project_root: str | Path) -> dict:
    root = Path(project_root); models, outputs = root / "models", root / "outputs"
    models.mkdir(exist_ok=True); outputs.mkdir(exist_ok=True)
    raw = load_dataset(dataset_path); validation = validation_summary(raw)
    X, y, cleaning_report = clean_model_data(raw)
    if y.nunique() < 2 or int(y.value_counts().min()) < 2:
        raise ValueError("At least two records in each of two or more Grade classes are required.")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
    classes = sorted(y.unique().astype(str).tolist())

    original_config, original_tuning = tune_knn(X_train, y_train, oversample=False)
    balanced_config, balanced_tuning = tune_knn(X_train, y_train, oversample=True)
    original_model = make_pipeline(**{key: original_config[key] for key in ("k", "weights", "p")}, oversample=False)
    balanced_model = make_pipeline(**{key: balanced_config[key] for key in ("k", "weights", "p")}, oversample=True)
    original_model.fit(X_train, y_train); balanced_model.fit(X_train, y_train)
    original_predictions, balanced_predictions = original_model.predict(X_test), balanced_model.predict(X_test)
    original_metrics = calculate_metrics(y_test, original_predictions, classes)
    balanced_metrics = calculate_metrics(y_test, balanced_predictions, classes)

    # Select using validation only, in the required priority order; the test set is never used to select a model.
    selected_key = max(("original_knn", original_config), ("balanced_knn", balanced_config), key=lambda item: tuple(item[1][key] for key in ("macro_f1", "balanced_accuracy", "weighted_f1", "accuracy")))[0]
    selected_model = original_model if selected_key == "original_knn" else balanced_model
    selected_metrics = original_metrics if selected_key == "original_knn" else balanced_metrics
    selected_config = original_config if selected_key == "original_knn" else balanced_config
    joblib.dump(selected_model, models / "knn_student_performance_pipeline.joblib")
    save_evaluation_artifacts(y_test, original_predictions, classes, outputs, prefix="original")
    save_evaluation_artifacts(y_test, balanced_predictions, classes, outputs, prefix="balanced")
    # Backward-compatible aliases point to the validation-selected model artifacts.
    selected_prefix = "original" if selected_key == "original_knn" else "balanced"
    (outputs / "classification_report.txt").write_text((outputs / f"{selected_prefix}_classification_report.txt").read_text(encoding="utf-8"), encoding="utf-8")
    import shutil
    shutil.copyfile(outputs / f"{selected_prefix}_confusion_matrix.png", outputs / "confusion_matrix.png")
    _save_exploratory_plots(raw, outputs)
    _save_tuning_plot(original_tuning if selected_key == "original_knn" else balanced_tuning, selected_config, outputs)

    metadata = {
        "algorithm": "K-Nearest Neighbors Classifier", "selected_model": "Original KNN" if selected_key == "original_knn" else "Balanced KNN (RandomOverSampler on training folds only)", "selected_model_key": selected_key,
        "selected_k": selected_config["k"], "selected_configuration": _model_summary(selected_config, selected_metrics, selected_key == "balanced_knn")["configuration"], "selected_metrics": selected_metrics, "feature_names": FEATURES, "target_name": TARGET, "excluded_leakage_columns": list(LEAKAGE_COLUMNS),
        "training_size": len(X_train), "testing_size": len(X_test), "dataset_information": {"path": str(dataset_path), "filename": Path(dataset_path).name, "rows": len(raw), "columns": len(raw.columns), "classes": classes},
        "data_cleaning_report": cleaning_report, "validation_summary": validation,
        "class_imbalance_note": "The primary synthetic data has a controlled, moderately uneven grade distribution. RandomOverSampler is evaluated only after train-fold preprocessing; the test data remains untouched.",
        "original_knn": _model_summary(original_config, original_metrics, False),
        "balanced_knn": _model_summary(balanced_config, balanced_metrics, True),
        "model_comparison": [
            {"model": "Original KNN", **{key: original_metrics[key] for key in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")}},
            {"model": "Balanced KNN", **{key: balanced_metrics[key] for key in ("accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")}},
        ],
        "validation_results": {"original_knn": original_tuning, "balanced_knn": balanced_tuning},
    }
    (models / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--dataset", default="Students Performance Dataset Original.csv"); parser.add_argument("--root", default=".")
    args = parser.parse_args(); result = train_project(args.dataset, args.root)
    print(json.dumps({"selected_model": result["selected_model"], "best_k": result["selected_k"], **result["selected_metrics"]}, indent=2))


if __name__ == "__main__":
    main()
