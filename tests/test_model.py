from pathlib import Path

import joblib
import pandas as pd

from cellsort.config import FEATURES, MODEL_PATH, PROCESSED_DIR


def test_saved_model_predicts_sensible_soh():
    if not Path(MODEL_PATH).exists():
        import pytest
        pytest.skip("model not trained yet")
    b = joblib.load(MODEL_PATH)
    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    p = b["model"].predict(df[FEATURES].head(50).to_numpy())
    assert ((p > 0) & (p < 120)).all()


def test_no_leakage_columns_in_features():
    assert "cycle" not in FEATURES and "capacity" not in FEATURES and "soh" not in FEATURES
