"""Make the report figures from processed data and leave-one-battery-out predictions.

Run:  python -m cellsort.figures
"""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from .config import FEATURES, FIG_DIR, GRADE_A_MIN, GRADE_B_MIN, MODEL_PATH, PROCESSED_DIR
from .grading import soh_to_grade


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    pred = pd.read_csv(PROCESSED_DIR / "loo_predictions.csv")
    res = pd.read_csv(PROCESSED_DIR / "results.csv")
    bundle = joblib.load(MODEL_PATH)
    best = bundle["name"]
    p = pred[f"pred_{best}"].to_numpy()
    y = pred["soh"].to_numpy()

    # 1. Degradation curves for the four classic 24 °C cells
    fig, ax = plt.subplots(figsize=(7, 4))
    for b in ["B0005", "B0006", "B0007", "B0018"]:
        d = df[df.battery_id == b]
        ax.plot(d.cycle, d.soh, label=b)
    ax.axhline(GRADE_A_MIN, ls="--", c="green", lw=1); ax.axhline(GRADE_B_MIN, ls="--", c="red", lw=1)
    ax.set(xlabel="Discharge cycle", ylabel="SoH (%)", title="SoH fades with use (NASA cells at 24 °C)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "soh_curves.png", dpi=150); plt.close(fig)

    # 2. Predicted vs actual (unseen batteries)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, p, s=6, alpha=0.4)
    lo, hi = 20, 105
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Measured SoH (%)", ylabel="Predicted SoH (%)",
           title=f"{best}: predictions on unseen batteries")
    fig.tight_layout(); fig.savefig(FIG_DIR / "pred_vs_actual.png", dpi=150); plt.close(fig)

    # 3. Grade confusion matrix
    gt = [soh_to_grade(v) for v in y]; gp = [soh_to_grade(v) for v in p]
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(gt, gp, labels=["A", "B", "C"], ax=ax, colorbar=False)
    ax.set_title("Grade: measured vs predicted")
    fig.tight_layout(); fig.savefig(FIG_DIR / "grade_confusion.png", dpi=150); plt.close(fig)

    # 4. Model comparison
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.barh(res.model, res.MAE_soh_pct, color=["#bbb", "#8ab", "#2a7", "#58c"])
    for i, v in enumerate(res.MAE_soh_pct):
        ax.text(v + 0.1, i, f"{v:.2f}", va="center")
    ax.invert_yaxis(); ax.set(xlabel="MAE of SoH (% points, lower is better)", title="Leave-one-battery-out error")
    fig.tight_layout(); fig.savefig(FIG_DIR / "model_comparison.png", dpi=150); plt.close(fig)

    # 5. Feature importance (Random Forest impurity importance, if the best model has it)
    model = bundle["model"]
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
        fig, ax = plt.subplots(figsize=(6, 4))
        imp.plot.barh(ax=ax, color="#2a7")
        ax.set(xlabel="Importance", title="Which quick readings matter most")
        fig.tight_layout(); fig.savefig(FIG_DIR / "feature_importance.png", dpi=150); plt.close(fig)

    # 6. Error per battery
    per = pred.assign(err=np.abs(p - y)).groupby("battery_id").err.mean().sort_values()
    fig, ax = plt.subplots(figsize=(9, 3.5))
    per.plot.bar(ax=ax, color="#58c")
    ax.set(ylabel="MAE (% points)", xlabel="", title="Error on each held-out battery")
    fig.tight_layout(); fig.savefig(FIG_DIR / "error_per_battery.png", dpi=150); plt.close(fig)
    per.round(2).to_csv(PROCESSED_DIR / "error_per_battery.csv")
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
