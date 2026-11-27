"""Dataset validation and leak-safe preprocessing construction."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Grade"
IDENTIFIER = "Student_ID"
LEAKAGE_COLUMNS = ("Student_ID", "Final_Score", "Total_Score", "Grade")
CATEGORICAL_FEATURES = ["Gender", "Department"]
NUMERICAL_FEATURES = [
    "Age", "Attendance (%)", "Midterm_Score", "Assignments_Avg", "Quizzes_Avg",
    "Participation_Score", "Projects_Score", "Study_Hours_per_Week",
    "Stress_Level (1-10)", "Sleep_Hours_per_Night",
]
FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
REQUIRED_COLUMNS = [IDENTIFIER, *FEATURES, "Final_Score", "Total_Score", TARGET]
RANGE_RULES = {
    "Age": (1, 120), "Attendance (%)": (0, 100), "Midterm_Score": (0, 100),
    "Final_Score": (0, 100), "Assignments_Avg": (0, 100), "Quizzes_Avg": (0, 100),
    "Participation_Score": (0, 100), "Projects_Score": (0, 100), "Total_Score": (0, 100),
    "Study_Hours_per_Week": (0, 168), "Stress_Level (1-10)": (1, 10),
    "Sleep_Hours_per_Night": (0, 24),
}


def load_dataset(dataset_path: str | Path) -> pd.DataFrame:
    """Load the original CSV without changing it and validate its schema."""
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset was not found: {path}")
    data = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")
    return data


def validation_summary(data: pd.DataFrame) -> dict[str, Any]:
    """Return transparent validation information; no original CSV values are altered."""
    invalid_counts: dict[str, int] = {}
    for column, (lower, upper) in RANGE_RULES.items():
        numeric = pd.to_numeric(data[column], errors="coerce")
        invalid_counts[column] = int(((numeric < lower) | (numeric > upper)).sum())
    return {
        "rows": int(data.shape[0]), "columns": int(data.shape[1]),
        "column_names": data.columns.tolist(), "missing_values": data.isna().sum().to_dict(),
        "duplicate_rows": int(data.duplicated().sum()),
        "data_types": {name: str(dtype) for name, dtype in data.dtypes.items()},
        "invalid_value_counts": invalid_counts,
        "categorical_unique_values": {col: sorted(data[col].dropna().astype(str).unique().tolist())
                                      for col in CATEGORICAL_FEATURES},
        "grade_distribution": data[TARGET].value_counts(dropna=False).to_dict(),
    }


def clean_model_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Prepare model inputs safely, reporting rows/values excluded or made missing.

    Target-less rows are excluded; impossible numeric values become missing and are
    median-imputed inside the train-only pipeline. The source dataframe remains intact.
    """
    prepared = data.copy()
    report = {"rows_with_missing_target_removed": int(prepared[TARGET].isna().sum()), "invalid_values_set_to_missing": 0}
    prepared = prepared.dropna(subset=[TARGET]).copy()
    prepared[TARGET] = prepared[TARGET].astype(str).str.strip()
    for column, (lower, upper) in RANGE_RULES.items():
        if column not in FEATURES:
            continue
        values = pd.to_numeric(prepared[column], errors="coerce")
        invalid = (values < lower) | (values > upper)
        report["invalid_values_set_to_missing"] += int(invalid.sum())
        prepared[column] = values.mask(invalid)
    return prepared[FEATURES], prepared[TARGET], report


def build_feature_preprocessor(
    numerical_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Build a train-only transformer for an explicitly supplied feature set.

    Keeping this generic lets the notebook compare the full legitimate-predictor
    benchmark with the project's final selected feature set without duplicating
    preprocessing logic.  The transformer is still fitted only by a Pipeline's
    ``fit`` call on the training data.
    """
    numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers = []
    if numerical_features:
        transformers.append(("numeric", numeric_pipeline, numerical_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))
    if not transformers:
        raise ValueError("At least one numerical or categorical feature is required.")
    return ColumnTransformer(transformers)


def build_preprocessor() -> ColumnTransformer:
    """Build the project-selected-feature preprocessor for the production model."""
    return build_feature_preprocessor(NUMERICAL_FEATURES, CATEGORICAL_FEATURES)
