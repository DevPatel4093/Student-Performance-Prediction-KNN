from pathlib import Path
from src.data_preprocessing import FEATURES, REQUIRED_COLUMNS, clean_model_data, load_dataset

ROOT = Path(__file__).resolve().parents[1]
def test_dataset_loads_and_has_required_columns():
    data = load_dataset(ROOT / "Students Performance Dataset Original.csv")
    assert set(REQUIRED_COLUMNS).issubset(data.columns)
def test_prepared_features_exclude_leakage():
    X, y, _ = clean_model_data(load_dataset(ROOT / "Students Performance Dataset Original.csv"))
    assert list(X.columns) == FEATURES
    assert "Student_ID" not in X and "Final_Score" not in X and "Total_Score" not in X
    assert len(X) == len(y)
