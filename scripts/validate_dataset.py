"""Validate the synthetic dataset and create the required quality-check plots."""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REQUIRED = ["Student_ID", "Gender", "Age", "Department", "Attendance (%)", "Midterm_Score", "Final_Score", "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score", "Total_Score", "Grade", "Study_Hours_per_Week", "Stress_Level (1-10)", "Sleep_Hours_per_Night"]
GRADE_COUNTS = {"A": 500, "B": 1250, "C": 1500, "D": 1250, "F": 500}
RANGES = {"Age": (18, 29), "Attendance (%)": (0, 100), "Midterm_Score": (0, 100), "Final_Score": (0, 100), "Assignments_Avg": (0, 100), "Quizzes_Avg": (0, 100), "Participation_Score": (0, 100), "Projects_Score": (0, 100), "Total_Score": (0, 100), "Study_Hours_per_Week": (0, 40), "Stress_Level (1-10)": (1, 10), "Sleep_Hours_per_Night": (4, 10)}
ORDER = ["A", "B", "C", "D", "F"]


def validate(data: pd.DataFrame) -> dict:
    errors: list[str] = []
    if list(data.columns) != REQUIRED: errors.append("Column schema/order does not match the required 16 columns.")
    if len(data) != 5000: errors.append(f"Expected 5,000 rows; found {len(data):,}.")
    if data["Student_ID"].nunique() != len(data) or not data["Student_ID"].str.fullmatch(r"S\d{4}").all(): errors.append("Student_ID values are not unique S0001--S5000 identifiers.")
    if data.duplicated().any(): errors.append(f"Found {int(data.duplicated().sum())} duplicate rows.")
    if data.isna().any().any(): errors.append("Missing values found.")
    if set(data["Gender"]) - {"Male", "Female", "Other"}: errors.append("Invalid Gender value.")
    if set(data["Department"]) - {"Computer Science", "Engineering", "Business", "Information Technology", "Data Science"}: errors.append("Invalid Department value.")
    if set(data["Grade"]) - set(ORDER): errors.append("Invalid Grade value.")
    for col, (low, high) in RANGES.items():
        if not pd.api.types.is_numeric_dtype(data[col]) or not data[col].between(low, high).all(): errors.append(f"Invalid type or range in {col}.")
    if not pd.api.types.is_integer_dtype(data["Age"]) or not pd.api.types.is_integer_dtype(data["Stress_Level (1-10)"]): errors.append("Age and Stress_Level must be integers.")
    counts = data["Grade"].value_counts().reindex(ORDER).to_dict()
    if counts != GRADE_COUNTS: errors.append(f"Incorrect grade distribution: {counts}")
    if errors: raise ValueError("Validation failed:\n- " + "\n- ".join(errors))
    return {"rows": len(data), "missing_values": int(data.isna().sum().sum()), "duplicate_rows": int(data.duplicated().sum()), "grade_distribution": counts}


def create_plots(data: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True); sns.set_theme(style="whitegrid")
    counts = data["Grade"].value_counts().reindex(ORDER)
    fig, ax = plt.subplots(figsize=(7, 4)); sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, palette="Blues_d", ax=ax); ax.set(title="Synthetic Grade Distribution", xlabel="Grade", ylabel="Students"); fig.tight_layout(); fig.savefig(output / "grade_distribution.png", dpi=180); plt.close(fig)
    for column, filename, title in [("Midterm_Score", "midterm_by_grade.png", "Midterm Score by Grade"), ("Attendance (%)", "attendance_by_grade.png", "Attendance by Grade"), ("Study_Hours_per_Week", "study_hours_by_grade.png", "Study Hours by Grade"), ("Total_Score", "total_score_by_grade.png", "Total Score by Grade")]:
        fig, ax = plt.subplots(figsize=(8, 5)); sns.boxplot(data=data, x="Grade", y=column, order=ORDER, hue="Grade", legend=False, palette="RdYlGn", ax=ax); ax.set_title(title); fig.tight_layout(); fig.savefig(output / filename, dpi=180); plt.close(fig)
    numeric = data.select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(12, 9)); sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax); ax.set_title("Correlation Heatmap: Numeric Features"); fig.tight_layout(); fig.savefig(output / "correlation_heatmap.png", dpi=180); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--dataset", default="data/Student_Performance_KNN_5000.csv"); args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]; data = pd.read_csv(root / args.dataset)
    summary = validate(data); create_plots(data, root / "outputs" / "dataset_validation")
    stats_cols = list(RANGES)
    print("VALIDATION PASSED")
    print("\nGrade distribution:\n" + data["Grade"].value_counts().reindex(ORDER).to_string())
    print("\nMean and standard deviation:\n" + data[stats_cols].agg(["mean", "std"]).T.round(2).to_string())
    print("\nFeature means by Grade:\n" + data.groupby("Grade", observed=True)[stats_cols].mean().reindex(ORDER).round(2).to_string())
    print("\nKey correlations:\n" + data[["Attendance (%)", "Midterm_Score", "Final_Score", "Total_Score", "Study_Hours_per_Week", "Stress_Level (1-10)", "Sleep_Hours_per_Night"]].corr()["Total_Score"].round(3).to_string())
    print("\nSummary:", summary)


if __name__ == "__main__":
    main()
