"""Build data/processed/features.csv from the raw NASA files.

Run:  python -m cellsort.build_dataset
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import PROCESSED_DIR, RAW_DIR
from .data import attach_latest_impedance, clean_discharge_metadata, load_discharge_metadata, load_impedance_metadata
from .features import quick_features


MISSING_DATA_HELP = """
Raw NASA battery data not found in {raw}.

The raw data is not stored in the GitHub repo (about 60 MB). Get it first:
    python scripts/download_data.py
or see the "About the data" section of README.md for the Kaggle / NASA options.

(You don't need the raw data to run the app or the tests: the processed
features and trained model are already in the repo.)
"""


def check_raw_data(raw_dir: Path) -> None:
    raw_dir = Path(raw_dir)
    needed = [raw_dir / "discharge_metadata.csv", raw_dir / "impedance_metadata.csv", raw_dir / "data"]
    if not all(p.exists() for p in needed) or not any((raw_dir / "data").glob("*.csv")):
        raise SystemExit(MISSING_DATA_HELP.format(raw=raw_dir))


def build(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, dict]:
    check_raw_data(raw_dir)
    meta = load_discharge_metadata(raw_dir)
    meta, report = clean_discharge_metadata(meta)
    meta = attach_latest_impedance(meta, load_impedance_metadata(raw_dir))

    rows, no_window = [], 0
    for r in meta.itertuples(index=False):
        cycle = pd.read_csv(Path(raw_dir) / "data" / r.filename)
        f = quick_features(cycle)
        if f is None:
            no_window += 1
            continue
        rows.append({"battery_id": r.battery_id, "test_id": r.test_id, "cycle": r.cycle,
                     "ambient_temp": r.ambient_temp, "re": r.re, "rct": r.rct,
                     **f, "capacity": r.capacity, "soh": r.soh})
    df = pd.DataFrame(rows)
    missing_imp = int(df[["re", "rct"]].isna().any(axis=1).sum())
    df = df.dropna().reset_index(drop=True)
    report.update({
        "dropped_no_load_window": no_window,
        "dropped_no_prior_impedance_or_nan": missing_imp,
        "final_rows": len(df),
        "final_batteries": int(df["battery_id"].nunique()),
    })
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "features.csv", index=False)
    (out_dir / "cleaning_report.json").write_text(json.dumps(report, indent=2))
    return df, report


if __name__ == "__main__":
    _, rep = build()
    print(json.dumps(rep, indent=2))
