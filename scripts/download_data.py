"""Download the NASA PCoE battery data (Kaggle CSV layout) into data/raw/.

Source of truth: NASA Prognostics Center of Excellence, "Li-ion Battery Aging Datasets"
(https://data.nasa.gov/dataset/li-ion-battery-aging-datasets). The CSV conversion is the
Kaggle "NASA Battery Dataset" layout; this script pulls the same files from public GitHub
mirrors so no Kaggle login is needed. Run:  python scripts/download_data.py
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
META = {
    "discharge_metadata.csv": "https://raw.githubusercontent.com/hossain-2002/BatteryMind/main/discharge_clean.csv",
    "impedance_metadata.csv": "https://raw.githubusercontent.com/keraiyassine/Battery-health-prediction/main/processed_data/cleaned_impedance_metadata.csv",
}
CYCLE_URL = "https://raw.githubusercontent.com/roaked/battery-degradation-forecast/main/data/{}"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                dest.write_bytes(r.read())
            return
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                raise RuntimeError(f"failed {url}: {e}") from e


def main() -> None:
    (RAW / "data").mkdir(parents=True, exist_ok=True)
    for name, url in META.items():
        fetch(url, RAW / name)
        print("ok", name)
    files = [r["filename"] for r in csv.DictReader(open(RAW / "discharge_metadata.csv"))]
    print(f"downloading {len(files)} discharge files ...")
    with cf.ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda f: fetch(CYCLE_URL.format(f), RAW / "data" / f), files))
    n = len(list((RAW / "data").glob("*.csv")))
    print(f"done: {n} files in {RAW / 'data'}")
    sys.exit(0 if n == len(files) else 1)


if __name__ == "__main__":
    main()
