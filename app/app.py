"""Streamlit dashboard for Student Performance Prediction using KNN."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from src.data_preprocessing import FEATURES, load_dataset, validation_summary
from src.predict import load_model, predict_grade

MODEL_PATH = ROOT / "models" / "knn_student_performance_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
DATASET_PATH = ROOT / "Students Performance Dataset Original.csv"
st.set_page_config(page_title="MLIS | Student Grade Prediction", page_icon="Student", layout="wide")
st.title("Student Performance Prediction")
st.caption("K-Nearest Neighbors (KNN) classification for academic grade prediction")

@st.cache_resource
def get_model(): return load_model(MODEL_PATH)
@st.cache_data
def get_data(): return load_dataset(DATASET_PATH)
@st.cache_data
def get_metadata(): return json.loads(METADATA_PATH.read_text(encoding="utf-8"))

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("Trained model files are missing. Run: python -m src.train_model"); st.stop()
try: model, metadata = get_model(), get_metadata()
except Exception as exc: st.error(f"Could not load the trained model: {exc}"); st.stop()
tabs = st.tabs(["Prediction", "Dataset Overview", "Grade Distribution", "Model Performance", "Confusion Matrix", "K Selection"])
with tabs[0]:
    st.subheader("Enter student information")
    with st.form("prediction_form"):
        student_id = st.text_input("Student ID", placeholder="S1025")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male", "Other"])
            age = st.number_input("Age", min_value=1, max_value=120, value=20)
            department = st.text_input("Department", value="Computer Science")
            attendance = st.number_input("Attendance (%)", min_value=0.0, max_value=100.0, value=80.0)
        with col2:
            midterm = st.number_input("Midterm Score", 0.0, 100.0, 70.0)
            assignments = st.number_input("Assignment Average", 0.0, 100.0, 75.0)
            quizzes = st.number_input("Quiz Average", 0.0, 100.0, 70.0)
            participation = st.number_input("Participation Score", 0.0, 100.0, 70.0)
        with col3:
            projects = st.number_input("Project Score", 0.0, 100.0, 75.0)
            study_hours = st.number_input("Study Hours per Week", 0.0, 168.0, 12.0)
            stress = st.number_input("Stress Level (1-10)", 1.0, 10.0, 5.0)
            sleep = st.number_input("Sleep Hours per Night", 0.0, 24.0, 7.0)
        submitted = st.form_submit_button("Predict Grade", type="primary")
    if submitted:
        try:
            grade, probabilities = predict_grade(model, **{"Gender": gender, "Age": age, "Department": department, "Attendance (%)": attendance, "Midterm_Score": midterm, "Assignments_Avg": assignments, "Quizzes_Avg": quizzes, "Participation_Score": participation, "Projects_Score": projects, "Study_Hours_per_Week": study_hours, "Stress_Level (1-10)": stress, "Sleep_Hours_per_Night": sleep})
            st.success(f"Predicted Grade: {grade}")
            st.write(f"**Student ID:** {student_id or 'Not provided'}  |  **Model Used:** K-Nearest Neighbors  |  **Best K:** {metadata['selected_k']}")
            if probabilities: st.bar_chart(pd.Series(probabilities, name="Probability"))
        except ValueError as exc: st.warning(str(exc))
with tabs[1]:
    try:
        data = get_data(); summary = validation_summary(data); st.metric("Records", summary["rows"]); st.dataframe(data.head(10), use_container_width=True); st.json({k: summary[k] for k in ("duplicate_rows", "invalid_value_counts", "categorical_unique_values")})
    except Exception as exc: st.error(f"Could not load dataset: {exc}")
with tabs[2]:
    data = get_data(); counts = data["Grade"].value_counts().sort_index()
    st.caption("Distribution shown from the unmodified original Kaggle dataset.")
    st.dataframe(counts.rename("Students").to_frame(), use_container_width=True)
    st.bar_chart(counts)
with tabs[3]:
    st.subheader("Original/all-feature vs selected-feature KNN")
    comparison = pd.DataFrame(metadata["model_comparison"]).set_index("model")
    st.dataframe(comparison.style.format("{:.3f}"), use_container_width=True)
    selected = {"configuration": metadata["selected_configuration"], "metrics": metadata["selected_metrics"]}
    config = selected["configuration"]
    st.info(f"Selected model: {metadata['selected_model']} | Best K: {config['k']} | Distance weighting: {config['distance_weighting']} | Training oversampling: {config['training_oversampling']}")
    st.caption("RandomOverSampler, when selected, is used only in training folds. The held-out test set is never oversampled or modified.")
    st.subheader("Class-wise performance: selected KNN")
    st.dataframe(pd.DataFrame(selected["metrics"]["per_class"]).T.style.format({"precision":"{:.3f}", "recall":"{:.3f}", "f1":"{:.3f}"}), use_container_width=True)
    selected_report = metadata.get("selected_report_prefix", "balanced" if metadata["selected_model_key"] == "balanced_knn" else "original")
    st.text((ROOT / "outputs" / f"{selected_report}_classification_report.txt").read_text(encoding="utf-8"))
with tabs[4]:
    first, second = st.columns(2)
    with first: st.caption("Original/all-feature KNN"); st.image(str(ROOT / "outputs" / "all_features_confusion_matrix.png"))
    with second: st.caption("Selected-feature KNN"); st.image(str(ROOT / "outputs" / "selected_features_confusion_matrix.png"))
with tabs[5]:
    st.info("K values 1-30 are selected in the accompanying notebook using training-only cross-validation macro F1, then balanced accuracy and accuracy as tie-breakers.")
