from pathlib import Path
import json
from src.predict import load_model
ROOT = Path(__file__).resolve().parents[1]
def test_saved_model_loads():
    model = load_model(ROOT / "models" / "knn_student_performance_pipeline.joblib")
    assert hasattr(model, "predict")
def test_metadata_has_selected_k():
    metadata = json.loads((ROOT / "models" / "model_metadata.json").read_text())
    assert 1 <= metadata["selected_k"] <= 30
    assert metadata["selected_model_key"] in {"original_knn", "balanced_knn", "selected_features"}
