# Student Performance Prediction Using K-Nearest Neighbors (KNN)

This MLIS project predicts a student's Grade from academic, demographic, and behavioural information. K-Nearest Neighbors (KNN) is the primary classifier.

## Dataset and integrity

The primary input is `Students Performance Dataset Original.csv`, the unmodified 5,000-record Kaggle source dataset retained in the project root. The older synthetic CSV is kept only as a historical project artifact and is not the active dataset. `Student_ID` remains an identifier; `Final_Score` and `Total_Score` remain available for reporting, but all three are explicitly excluded from the final selected-feature model to prevent leakage.

The 12 KNN features are Gender, Age, Department, Attendance (%), Midterm_Score, Assignments_Avg, Quizzes_Avg, Participation_Score, Projects_Score, Study_Hours_per_Week, Stress_Level (1-10), and Sleep_Hours_per_Night. The target is Grade.

The synthetic data is generated from an unobserved academic-performance tendency that influences assessment, attendance, participation, and study habits. Each observable feature includes independent measurement noise and Grade includes controlled outcome noise. Gender and Department do not determine Grade.

## Methodology

Categorical fields are imputed and one-hot encoded; numerical fields are median-imputed and standardized. A `ColumnTransformer` is contained in a scikit-learn Pipeline, so it is fitted only on training folds. Data uses an 80/20 stratified train/test split with `random_state=42`.

K values 1-30, uniform/distance weighting, and Manhattan/Euclidean distance are assessed using stratified cross-validation. Model selection prioritizes macro F1, then balanced accuracy, weighted F1, and accuracy. The held-out test set is evaluated exactly once and is never resampled or otherwise modified.

The project also compares an original KNN with a RandomOverSampler KNN. Oversampling is applied only inside training folds and retained only when it improves the validation selection criteria.

## Project structure

```text
Students Performance Dataset Original.csv  Primary, unmodified Kaggle dataset
data/       Historical synthetic dataset artifact
scripts/    Dataset generation and validation utilities
src/        Reusable loading, preprocessing, training, evaluation, prediction modules
app/app.py  Streamlit dashboard
models/     Saved complete KNN pipeline and metadata
outputs/    Evaluation reports and charts
notebooks/  Reproducible analysis notebook
tests/      Basic loading, preprocessing, model, and prediction tests
```

## Installation and usage

```powershell
python -m pip install -r requirements.txt
python -m src.train_model
python -m pytest
streamlit run app/app.py
```

## Evaluation

Current metrics, model configuration, class-wise performance, and tuning results are saved in `models/model_metadata.json`. Confusion matrices, classification reports, grade distribution, correlation heatmap, and K-selection plot are written to `outputs/`.

## Limitations

This project dataset is not evidence about real students. KNN can be sensitive to feature quality and categories not represented in training. Predictions are decision support only and do not replace educator judgment.
