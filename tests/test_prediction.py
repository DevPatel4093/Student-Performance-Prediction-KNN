from pathlib import Path
import json
from src.predict import load_model, predict_grade
ROOT = Path(__file__).resolve().parents[1]
def test_prediction_returns_dataset_grade():
    model = load_model(ROOT / "models" / "knn_student_performance_pipeline.joblib")
    grade, probabilities = predict_grade(model, **{"Gender":"Female", "Age":20, "Department":"Computer Science", "Attendance (%)":85, "Midterm_Score":75, "Assignments_Avg":78, "Quizzes_Avg":74, "Participation_Score":80, "Projects_Score":77, "Study_Hours_per_Week":14, "Stress_Level (1-10)":5, "Sleep_Hours_per_Night":7})
    classes = json.loads((ROOT / "models" / "model_metadata.json").read_text())["dataset_information"]["classes"]
    assert grade in classes and abs(sum(probabilities.values()) - 1) < 1e-9
