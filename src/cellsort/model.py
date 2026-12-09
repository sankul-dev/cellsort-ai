"""Train SoH regressors and evaluate them on batteries they have never seen.

Run:  python -m cellsort.model
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, MODEL_PATH, PROCESSED_DIR
from .grading import soh_to_grade

SEED = 42


def candidate_models() -> dict:
    return {
        "Baseline (predict mean)": DummyRegressor(strategy="mean"),
        "Linear (Ridge)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=3,
                                               n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05,
                                                           max_leaf_nodes=15, random_state=SEED),
    }


def battery_wise_predictions(model, df: pd.DataFrame) -> np.ndarray:
    """Leave-one-battery-out: each battery is predicted by a model that never saw it."""
    X, y, groups = df[FEATURES].to_numpy(), df["soh"].to_numpy(), df["battery_id"].to_numpy()
    pred = np.empty_like(y, dtype=float)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = clone_fit(model, X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def clone_fit(model, X, y):
    from sklearn.base import clone
    return clone(model).fit(X, y)


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    gt = [soh_to_grade(v) for v in y]
    gp = [soh_to_grade(v) for v in pred]
    return {
        "MAE_soh_pct": round(float(mean_absolute_error(y, pred)), 2),
        "RMSE_soh_pct": round(float(np.sqrt(mean_squared_error(y, pred))), 2),
        "R2": round(float(r2_score(y, pred)), 3),
        "grade_accuracy": round(float(accuracy_score(gt, gp)), 3),
        "grade_macro_F1": round(float(f1_score(gt, gp, average="macro")), 3),
    }


def evaluate_all(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, preds = [], {}
    for name, model in candidate_models().items():
        p = battery_wise_predictions(model, df)
        preds[name] = p
        rows.append({"model": name, **metrics(df["soh"].to_numpy(), p)})
    return pd.DataFrame(rows), preds


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    table, preds = evaluate_all(df)
    print(table.to_string(index=False))

    best = table[table["model"] != "Baseline (predict mean)"].sort_values("MAE_soh_pct").iloc[0]
    name = best["model"]
    out = df[["battery_id", "cycle", "soh"]].copy()
    for k, p in preds.items():
        out[f"pred_{k}"] = p
    out.to_csv(PROCESSED_DIR / "loo_predictions.csv", index=False)
    table.to_csv(PROCESSED_DIR / "results.csv", index=False)

    final = clone_fit(candidate_models()[name], df[FEATURES].to_numpy(), df["soh"].to_numpy())
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "name": name,
                 "mae": float(best["MAE_soh_pct"]), "n_train": len(df)}, MODEL_PATH, compress=3)
    (PROCESSED_DIR / "best_model.json").write_text(json.dumps(best.to_dict(), indent=2))
    print(f"\nSaved best model: {name} -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
