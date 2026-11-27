"""Reusable model loading and student-grade prediction functions."""
from __future__ import annotations
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from .data_preprocessing import FEATURES, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def load_model(model_path: str | Path):
    path = Path(model_path)
    if not path.exists(): raise FileNotFoundError(f"Trained model was not found: {path}")
    return joblib.load(path)


def predict_grade(model: Any, **student: Any) -> tuple[str, dict[str, float]]:
    missing = sorted(set(FEATURES) - set(student))
    if missing: raise ValueError(f"Missing prediction fields: {', '.join(missing)}")
    row = {feature: student[feature] for feature in FEATURES}
    for field in NUMERICAL_FEATURES:
        try: row[field] = float(row[field])
        except (TypeError, ValueError) as exc: raise ValueError(f"{field} must be numeric.") from exc
    for field in CATEGORICAL_FEATURES:
        if not str(row[field]).strip(): raise ValueError(f"{field} cannot be blank.")
    prediction = str(model.predict(pd.DataFrame([row]))[0])
    probabilities = dict(zip(model.classes_.astype(str), map(float, model.predict_proba(pd.DataFrame([row]))[0]))) if hasattr(model, "predict_proba") else {}
    return prediction, probabilities
