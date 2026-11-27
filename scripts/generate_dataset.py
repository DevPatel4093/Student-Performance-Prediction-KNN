"""Generate the reproducible synthetic dataset for the MLIS KNN project."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 20260809
GRADE_COUNTS = {"A": 500, "B": 1250, "C": 1500, "D": 1250, "F": 500}


def clipped(values: np.ndarray, low: float, high: float, decimals: int = 1) -> np.ndarray:
    return np.round(np.clip(values, low, high), decimals)


def make_dataset(n: int = 5000, seed: int = SEED) -> pd.DataFrame:
    if n != 5000:
        raise ValueError("This project specification requires exactly 5,000 records.")
    rng = np.random.default_rng(seed)
    # Latent academic performance is the common, unobserved factor behind the
    # observable learning behaviours and assessments.  It is not saved to the
    # dataset or passed to KNN.  Each observable feature has independent noise,
    # so the resulting classification problem is realistic rather than perfectly
    # separable. Grade bands are applied to a noisy latent outcome to preserve
    # the specified class counts without assigning grades randomly.
    academic_performance = rng.normal(0, 1, n)
    engagement = 0.55 * academic_performance + rng.normal(0, 0.65, n)
    wellbeing = rng.normal(0, 1, n)
    assessment_variation = rng.normal(0, 0.45, n)

    departments = np.array(["Computer Science", "Engineering", "Business", "Information Technology", "Data Science"])
    department = rng.choice(departments, n, p=[.25, .25, .20, .18, .12])
    gender = rng.choice(np.array(["Male", "Female", "Other"]), n, p=[.49, .48, .03])
    age = np.clip(np.rint(rng.normal(20.8, 1.9, n)), 18, 29).astype(int)

    attendance = clipped(74 + 14 * academic_performance + 4 * engagement + rng.normal(0, 4.5, n), 35, 100)
    study_hours = clipped(14 + 5 * academic_performance + 2 * engagement + rng.normal(0, 2.7, n), 2, 35)
    sleep = clipped(7.0 + .20 * wellbeing + .10 * academic_performance + rng.normal(0, .50, n), 4.5, 9.5)
    stress = np.clip(np.rint(5.8 - .45 * wellbeing - .35 * academic_performance + rng.normal(0, .9, n)), 1, 10).astype(int)
    participation = clipped(62 + 14 * academic_performance + 6 * engagement + rng.normal(0, 5.0, n), 15, 100)
    assignments = clipped(70 + 15 * academic_performance + 3 * engagement - .5 * stress + rng.normal(0, 5.0, n), 20, 100)
    quizzes = clipped(68 + 16 * academic_performance + 2 * engagement - .6 * stress + rng.normal(0, 5.5, n), 15, 100)
    projects = clipped(70 + 15 * academic_performance + 4 * engagement - .4 * stress + rng.normal(0, 5.0, n), 20, 100)
    midterm = clipped(68 + 17 * academic_performance + 2 * engagement - .5 * stress + 2.0 * assessment_variation + rng.normal(0, 5.0, n), 10, 100)
    final = clipped(69 + 17 * academic_performance + 2 * engagement - .5 * stress + 2.0 * assessment_variation + rng.normal(0, 5.0, n), 10, 100)

    total = clipped(.22 * midterm + .28 * final + .16 * assignments + .12 * quizzes + .05 * participation + .17 * projects, 0, 100)
    # This intentionally does not use Total_Score or Final_Score. It is a noisy
    # latent academic outcome, which creates meaningful overlap near grade bands.
    grade_signal = academic_performance + .16 * engagement - .06 * stress + .04 * wellbeing + rng.normal(0, .10, n)
    ranked = np.argsort(grade_signal)[::-1]
    grades = np.empty(n, dtype=object)
    start = 0
    for grade in ("A", "B", "C", "D", "F"):
        end = start + GRADE_COUNTS[grade]
        grades[ranked[start:end]] = grade
        start = end

    return pd.DataFrame({
        "Student_ID": [f"S{i:04d}" for i in range(1, n + 1)], "Gender": gender, "Age": age,
        "Department": department, "Attendance (%)": attendance, "Midterm_Score": midterm,
        "Final_Score": final, "Assignments_Avg": assignments, "Quizzes_Avg": quizzes,
        "Participation_Score": participation, "Projects_Score": projects, "Total_Score": total,
        "Grade": grades, "Study_Hours_per_Week": study_hours,
        "Stress_Level (1-10)": stress, "Sleep_Hours_per_Night": sleep,
    })


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    path = root / "data" / "Student_Performance_KNN_5000.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = make_dataset()
    data.to_csv(path, index=False)
    print(f"Created {path} with {len(data):,} records.")
    print(data["Grade"].value_counts().reindex(["A", "B", "C", "D", "F"]).to_string())


if __name__ == "__main__":
    main()
