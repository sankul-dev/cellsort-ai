"""Run the full pipeline: build features -> train/evaluate -> figures.

Run from the repo root:  python scripts/run_all.py
(Download the data first with: python scripts/download_data.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cellsort import build_dataset, figures, model  # noqa: E402

if __name__ == "__main__":
    _, report = build_dataset.build()
    print("cleaning:", report)
    model.main()
    figures.main()
