"""Load and clean NASA PCoE battery metadata (Kaggle CSV layout)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import RATED_CAPACITY_AH

# Physically implausible capacities for a 2 Ah cell: failed / aborted tests
# (capacity ~0) or mis-logged values well above the rating.
MIN_VALID_CAPACITY_AH = 0.5
MAX_VALID_CAPACITY_AH = 2.1


def load_discharge_metadata(raw_dir: Path) -> pd.DataFrame:
    """Discharge tests with a numeric capacity and SoH label, sorted by battery and test order."""
    df = pd.read_csv(Path(raw_dir) / "discharge_metadata.csv")
    df = df[df["type"] == "discharge"].copy()
    df["capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")
    df["soh"] = df["capacity"] / RATED_CAPACITY_AH * 100.0
    df = df.rename(columns={"ambient_temperature": "ambient_temp"})
    df = df.sort_values(["battery_id", "test_id"]).reset_index(drop=True)
    df["cycle"] = df.groupby("battery_id").cumcount() + 1
    return df[["battery_id", "test_id", "cycle", "filename", "ambient_temp", "capacity", "soh"]]


def clean_discharge_metadata(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop rows with missing or impossible capacity. Returns cleaned frame and a drop report."""
    before = len(df)
    missing = df["capacity"].isna()
    too_low = df["capacity"] < MIN_VALID_CAPACITY_AH
    too_high = df["capacity"] > MAX_VALID_CAPACITY_AH
    keep = ~(missing | too_low | too_high)
    report = {
        "rows_before": before,
        "dropped_missing": int(missing.sum()),
        "dropped_below_0.5Ah": int((too_low & ~missing).sum()),
        "dropped_above_2.1Ah": int((too_high & ~missing).sum()),
        "rows_after": int(keep.sum()),
    }
    return df[keep].reset_index(drop=True), report


def _to_real(value) -> float:
    """Some CSV versions store Re/Rct as complex numbers like '(0.056+0.001j)'. Keep the real part."""
    try:
        return float(complex(str(value).strip().replace(" ", "")).real)
    except ValueError:
        return float("nan")


def load_impedance_metadata(raw_dir: Path) -> pd.DataFrame:
    """Impedance tests: electrolyte resistance Re and charge-transfer resistance Rct (ohm)."""
    df = pd.read_csv(Path(raw_dir) / "impedance_metadata.csv")
    df = df[df["type"] == "impedance"].copy()
    for col in ("Re", "Rct"):
        df[col] = df[col].map(_to_real)
    df = df.dropna(subset=["Re", "Rct"])
    # Keep physically sensible values (complex-valued or negative entries are fitting failures).
    df = df[(df["Re"] > 0) & (df["Re"] < 1) & (df["Rct"] > 0) & (df["Rct"] < 1)]
    df = df.rename(columns={"Re": "re", "Rct": "rct"})
    return df[["battery_id", "test_id", "re", "rct"]].sort_values(["battery_id", "test_id"]).reset_index(drop=True)


def attach_latest_impedance(discharge: pd.DataFrame, impedance: pd.DataFrame) -> pd.DataFrame:
    """For each discharge, attach Re/Rct from the most recent impedance test BEFORE it (no future leakage)."""
    out = []
    for bid, d in discharge.groupby("battery_id", sort=False):
        imp = impedance[impedance["battery_id"] == bid][["test_id", "re", "rct"]].sort_values("test_id")
        d = d.sort_values("test_id")
        if imp.empty:
            d = d.assign(re=float("nan"), rct=float("nan"))
        else:
            d = pd.merge_asof(d, imp, on="test_id", direction="backward", allow_exact_matches=False)
        out.append(d)
    return pd.concat(out, ignore_index=True)
