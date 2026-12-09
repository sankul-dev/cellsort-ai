"""CellSort AI web app.  Run:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cellsort.config import FEATURES, MODEL_PATH, PROCESSED_DIR  # noqa: E402
from cellsort.features import features_from_readings  # noqa: E402
from cellsort.grading import grade  # noqa: E402

st.set_page_config(page_title="CellSort AI", page_icon="🔋", layout="wide")


IN_BROWSER = sys.platform == "emscripten"  # True when running on the GitHub Pages live demo (stlite)


def _measured_mae() -> float:
    import json
    try:
        return float(json.loads((PROCESSED_DIR / "best_model.json").read_text())["MAE_soh_pct"])
    except Exception:  # noqa: BLE001
        return 6.5


@st.cache_resource(show_spinner="Getting the model ready...")
def load_model():
    """Load the saved model. In the browser, or if the saved file doesn't match the installed
    scikit-learn version, train the same Random Forest from features.csv (takes a few seconds)."""
    if not IN_BROWSER:
        try:
            import joblib
            b = joblib.load(MODEL_PATH)
            return b["model"], b["name"], b["mae"]
        except Exception:  # noqa: BLE001
            pass
    from sklearn.ensemble import RandomForestRegressor
    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    m = RandomForestRegressor(n_estimators=120 if IN_BROWSER else 300, max_depth=12, min_samples_leaf=3,
                              n_jobs=1 if IN_BROWSER else -1, random_state=42)
    m.fit(df[FEATURES].to_numpy(), df["soh"].to_numpy())
    return m, "Random Forest", _measured_mae()


@st.cache_data
def examples() -> dict:
    """Two real test rows from the NASA data: one healthy cell, one worn cell."""
    df = pd.read_csv(PROCESSED_DIR / "features.csv")
    b5 = df[df.battery_id == "B0005"].sort_values("cycle")
    b6 = df[df.battery_id == "B0006"].sort_values("cycle")
    a = b5.iloc[0]   # earliest usable test: healthy
    c = b6.iloc[-1]  # last test: worn out
    return {f"Healthy cell (B0005, cycle {int(a.cycle)})": a, f"Worn cell (B0006, cycle {int(c.cycle)})": c}


DEFAULTS = dict(ambient_temp=24.0, load_current=2.0, v_rest=4.19, v_10=3.97, v_60=3.90, v_120=3.86,
                temp_start=24.5, temp_120=25.8, re=0.055, rct=0.08)

if "inp" not in st.session_state:
    st.session_state.inp = DEFAULTS.copy()
if "history" not in st.session_state:
    st.session_state.history = []

model, model_name, mae = load_model()

st.title("🔋 CellSort AI")
st.caption("Grade a retired Li-ion cell for reuse, repurposing or recycling from 2 minutes of readings. "
           f"Model: {model_name}, typical error ±{mae:.1f} % SoH on batteries it never saw.")

with st.sidebar:
    st.header("Load a real example")
    for label, row in examples().items():
        if st.button(label, width="stretch"):
            st.session_state.inp = dict(
                ambient_temp=float(row.ambient_temp), load_current=float(row.load_current),
                v_rest=float(row.v_rest), v_10=float(row.v_10), v_60=float(row.v_60), v_120=float(row.v_120),
                temp_start=float(row.temp_start), temp_120=float(row.temp_start + row.temp_rise_120),
                re=float(row.re), rct=float(row.rct))
            st.session_state.example_truth = float(row.soh)
            st.rerun()
    if "example_truth" in st.session_state:
        st.info(f"Measured SoH of this example: {st.session_state.example_truth:.1f} %. "
                "(This cell was in the training data. The honest error on unseen batteries is in the report.)")
    st.markdown("---")
    st.markdown("**Grades**  \nA: SoH ≥ 80 % → reuse  \nB: 70–80 % → repurpose  \nC: < 70 % or safety flag → recycle")

inp = st.session_state.inp
c1, c2, c3 = st.columns(3)
with c1:
    st.subheader("Cell")
    battery_id = st.text_input("Battery ID", "B-0001")
    chemistry = st.selectbox("Chemistry", ["NMC / NCA (18650)", "LFP", "Other / unknown"])
    ambient = st.number_input("Room temperature (°C)", value=inp["ambient_temp"], step=1.0)
    swollen = st.checkbox("Swollen, leaking or damaged casing")
with c2:
    st.subheader("Load test (first 2 min)")
    current = st.number_input("Load current (A)", value=inp["load_current"], min_value=0.1, step=0.1)
    v_rest = st.number_input("Voltage before load (V)", value=inp["v_rest"], step=0.01, format="%.3f")
    v_10 = st.number_input("Voltage at 10 s (V)", value=inp["v_10"], step=0.01, format="%.3f")
    v_60 = st.number_input("Voltage at 60 s (V)", value=inp["v_60"], step=0.01, format="%.3f")
    v_120 = st.number_input("Voltage at 120 s (V)", value=inp["v_120"], step=0.01, format="%.3f")
with c3:
    st.subheader("Temperature and resistance")
    t0 = st.number_input("Cell temperature at start (°C)", value=inp["temp_start"], step=0.5)
    t120 = st.number_input("Cell temperature at 120 s (°C)", value=inp["temp_120"], step=0.5)
    re = st.number_input("Re, electrolyte resistance (Ω)", value=inp["re"], step=0.005, format="%.4f")
    rct = st.number_input("Rct, charge-transfer resistance (Ω)", value=inp["rct"], step=0.005, format="%.4f")

if chemistry != "NMC / NCA (18650)":
    st.warning("The model was trained on 18650 NMC/NCA-type cells (NASA data). Treat other chemistries as indicative only.")

if st.button("Grade this cell", type="primary", width="stretch"):
    try:
        f = features_from_readings(ambient_temp=ambient, load_current=current, v_rest=v_rest, v_10=v_10,
                                   v_60=v_60, v_120=v_120, temp_start=t0, temp_120=t120, re=re, rct=rct)
    except ValueError as e:
        st.error(str(e)); st.stop()
    soh = float(model.predict(pd.DataFrame([f])[FEATURES].to_numpy())[0])
    r = grade(soh, swollen=swollen, max_temp_c=max(t0, t120), min_voltage_v=v_rest, uncertainty=mae)
    colour = {"A": "#1b9e4b", "B": "#e0a100", "C": "#c62828"}[r.grade]
    m1, m2, m3 = st.columns([1, 1, 2])
    m1.metric("Estimated SoH", f"{soh:.1f} %")
    m2.markdown(f"<div style='font-size:64px;font-weight:700;color:{colour};line-height:1'>{r.grade}</div>",
                unsafe_allow_html=True)
    m3.markdown(f"**Route:** {r.route}  \n" + ("🚩 **Safety flag**  \n" if r.safety_flag else "")
                + "  \n".join(f"• {x}" for x in r.reasons))
    if r.borderline:
        st.warning("Borderline: the estimate is close to a grade limit. Confirm with a full capacity test.")
    st.session_state.history.append({"battery_id": battery_id, "chemistry": chemistry, **r.as_dict()})

if st.session_state.history:
    st.subheader("Records this session (battery passport)")
    hist = pd.DataFrame(st.session_state.history)
    st.dataframe(hist, width="stretch")
    st.download_button("Download records (CSV)", hist.to_csv(index=False), "cellsort_records.csv", "text/csv")

st.caption("Prototype for study. Only trained staff should handle, charge or test real retired batteries.")
