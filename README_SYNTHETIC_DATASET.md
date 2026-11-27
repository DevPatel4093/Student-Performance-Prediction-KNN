# Student Performance Prediction Using K-Nearest Neighbors (KNN)

## Purpose and scope

`data/Student_Performance_KNN_5000.csv` is a reproducible synthetic dataset created for the MLIS academic project. It contains 5,000 college-student observations and is separate from, and does not alter, the existing Kaggle data.

**The dataset is synthetically generated for academic and experimental purposes. It does not represent real student records or real student outcomes.**

## Features

The dataset has 16 columns: `Student_ID` (unique identifier); `Gender`; `Age`; `Department`; `Attendance (%)`; `Midterm_Score`; `Final_Score`; `Assignments_Avg`; `Quizzes_Avg`; `Participation_Score` (0--10); `Projects_Score`; `Total_Score`; `Grade`; `Study_Hours_per_Week`; `Stress_Level (1-10)`; and `Sleep_Hours_per_Night`.

The target is `Grade`. Its exact controlled distribution is A: 500, B: 1,250, C: 1,500, D: 1,250, and F: 500. All score values are on 0--100 scales unless stated otherwise.

## Generation methodology

The generator uses a fixed seed (`20260809`) and creates latent ability, engagement, health, and assessment-variation factors. These factors influence academic scores and behavior with independent random noise. Thus higher achievement tends to align with attendance, study hours, and component scores, while substantial overlap and exceptions remain. Stress and sleep have modest, noisy associations rather than deterministic effects.

`Total_Score` uses this documented formula:

`0.22 × Midterm + 0.28 × Final + 0.16 × Assignments + 0.12 × Quizzes + 0.05 × (Participation × 10) + 0.17 × Projects`.

Grades are formed by ranking a noisy latent grade signal based partly on Total Score, engagement, stress, sleep, and independent noise, then applying the requested count cutoffs. Consequently, Grade is related to performance but is not an exclusive threshold rule on `Total_Score`.

## Validation and KNN analysis

Run from the project root:

```powershell
python scripts/generate_dataset.py
python scripts/validate_dataset.py
python scripts/train_knn_synthetic.py
```

Validation fails on schema, record count, identifier uniqueness, duplicates, missing data, types/ranges, categories, or grade counts. It also prints descriptive statistics, grade-level means, key correlations, and saves the six requested charts in `outputs/dataset_validation/`.

The KNN experiment uses exactly 12 inputs: Gender, Age, Department, Attendance, Midterm, Assignments, Quizzes, Participation, Projects, Study Hours, Stress, and Sleep. `Student_ID`, `Final_Score`, and `Total_Score` are explicitly excluded to avoid leakage. An 80/20 stratified split uses `random_state=42`; one-hot encoding and scaling are fitted inside the training pipeline only. K values 1--30 and uniform/distance weights are compared by cross-validated macro F1, with balanced accuracy as a tie-breaker. The final test report contains accuracy, balanced accuracy, macro precision/recall/F1, and weighted F1.

## Limitations

The correlations, departmental mix, and grading mechanism are designed for methodological practice rather than institutional inference. Synthetic patterns may not match any real university or student population, and results must not be used for educational decisions about real people.
