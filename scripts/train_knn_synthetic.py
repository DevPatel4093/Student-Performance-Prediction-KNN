"""Leak-safe KNN tuning and final evaluation for the synthetic MLIS dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = ["Gender", "Age", "Department", "Attendance (%)", "Midterm_Score", "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score", "Study_Hours_per_Week", "Stress_Level (1-10)", "Sleep_Hours_per_Night"]
CATEGORICAL = ["Gender", "Department"]
NUMERIC = [x for x in FEATURES if x not in CATEGORICAL]


def pipeline(k: int, weights: str) -> Pipeline:
    prep = ColumnTransformer([("numeric", StandardScaler(), NUMERIC), ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    return Pipeline([("preprocessor", prep), ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights))])


def metrics(y_true, prediction) -> dict[str, float]:
    precision, recall, macro_f1, _ = precision_recall_fscore_support(y_true, prediction, average="macro", zero_division=0)
    _, _, weighted_f1, _ = precision_recall_fscore_support(y_true, prediction, average="weighted", zero_division=0)
    return {"accuracy": accuracy_score(y_true, prediction), "balanced_accuracy": balanced_accuracy_score(y_true, prediction), "macro_precision": precision, "macro_recall": recall, "macro_f1": macro_f1, "weighted_f1": weighted_f1}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--dataset", default="data/Student_Performance_KNN_5000.csv"); args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]; data = pd.read_csv(root / args.dataset)
    forbidden = {"Student_ID", "Final_Score", "Total_Score", "Grade"}
    if forbidden & set(FEATURES): raise ValueError("Leakage columns appeared in model inputs.")
    X, y = data[FEATURES], data["Grade"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for k in range(1, 31):
        for weights in ("uniform", "distance"):
            result = cross_validate(pipeline(k, weights), X_train, y_train, cv=cv, scoring={"macro_f1": "f1_macro", "balanced_accuracy": "balanced_accuracy"}, n_jobs=1)
            rows.append({"k": k, "weights": weights, "cv_macro_f1": float(result["test_macro_f1"].mean()), "cv_balanced_accuracy": float(result["test_balanced_accuracy"].mean())})
    # Selection prioritizes macro F1; balanced accuracy resolves ties.
    best = max(rows, key=lambda r: (r["cv_macro_f1"], r["cv_balanced_accuracy"]))
    model = pipeline(best["k"], best["weights"]); model.fit(X_train, y_train)
    outcome = {"selected": best, "test_metrics": metrics(y_test, model.predict(X_test)), "train_records": len(X_train), "test_records": len(X_test), "features": FEATURES, "excluded": sorted(forbidden)}
    output = root / "outputs" / "dataset_validation" / "knn_evaluation.json"
    output.write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
