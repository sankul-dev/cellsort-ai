# 🔋 CellSort AI

**Should this used lithium-ion cell be reused, repurposed or recycled?**
CellSort AI answers that from about 2 minutes of readings, instead of a 2–3 hour full capacity test.

**▶ Live demo:** https://sankul-dev.github.io/cellsort-ai/ (runs entirely in your browser, nothing to install)

[![tests](https://github.com/sankul-dev/cellsort-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sankul-dev/cellsort-ai/actions/workflows/tests.yml)

I built this as my Advances in AI mini project in the first semester of my M.Tech in AI & Data Science (G H Raisoni International Skill Tech University, Pune), guided by Dr Priyanka Singh.

---

## Why I built it

India can recycle roughly 2 GWh of Li-ion batteries today, while up to 128 GWh may need handling by 2030 (NITI Aayog). Most EV batteries still hold 70–80% of their capacity when they retire, so a lot of them deserve a second life. The hard part is telling good cells from bad ones quickly. A voltage reading says very little, and a full charge–discharge test takes hours. I've worked around battery recycling on the business side, so this is a gap I've seen up close.

So I set myself a simple goal: estimate a cell's **State of Health (SoH)** from quick readings, and turn it into a clear decision.

| Grade | Rule | What happens to the cell |
|---|---|---|
| 🟢 **A** | SoH ≥ 80% | Reuse, e.g. home or telecom energy storage |
| 🟡 **B** | 70% ≤ SoH < 80% | Repurpose for lighter-duty use |
| 🔴 **C** | SoH < 70%, **or** swollen / above 45 °C / below 2.5 V | Recycle. Unsafe cells are held for expert handling first |

*SoH = capacity the cell can give today ÷ its rated capacity when new.*

## How it works

```
first 120 s under load  +  last resistance test
            │
            ▼
   12 quick-test features  ──►  Random Forest  ──►  SoH %  ──►  rules  ──►  grade + safety flag + record
```

The features are things you can actually measure in a couple of minutes: the instant voltage drop when the load switches on (which gives the internal resistance, `r_dc = (V_rest − V_10s) / I`), voltage at 10, 60 and 120 s, how much it sags, how much the cell warms up, the load current, room temperature, and the two impedance values Re and Rct from the cell's most recent resistance test.

Two choices I made on purpose:
- **No cycle count as an input.** A recycler has no idea how many cycles a used cell has done, so the model shouldn't depend on it.
- **Only past resistance tests.** For each discharge I only use an impedance test taken *before* it, so no information leaks in from the future.

## Results

I tested every model **only on batteries it had never seen** (leave-one-battery-out, 34 folds). A random split would have mixed cycles of the same battery into training and testing and made the numbers look much better than they really are.

| Model | MAE (SoH %) | RMSE | R² | Grade accuracy | Grade macro-F1 |
|---|---|---|---|---|---|
| Baseline (always predict the average) | 12.47 | 15.24 | −0.05 | 21.8% | 0.12 |
| Linear (Ridge) | 8.47 | 10.43 | 0.51 | 63.8% | 0.60 |
| **Random Forest** | **6.48** | **9.72** | **0.57** | **77.2%** | **0.75** |
| Gradient Boosting | 7.45 | 10.51 | 0.50 | 74.6% | 0.72 |

What I took away from it:
- The single most useful reading is the **voltage drop in the first 10 seconds** of load. That's internal resistance, which rises as a cell ages, so it matches the physics.
- The dangerous mistake (a worn-out C cell graded as reusable A) happened **4 times out of 1,053**.
- The model is not equally good on every cell. Most held-out batteries are within 1–5%, but a few tested at 4 A or at 4 °C are off by ~20%. There simply aren't enough similar cells to learn from. That's my main lesson from this project: a model is only as good as how similar its training data is to what it meets in the real world.

<p float="left">
<img src="reports/figures/pred_vs_actual.png" width="360"/>
<img src="reports/figures/grade_confusion.png" width="320"/>
</p>

More charts are in [`reports/figures/`](reports/figures), and the full write-up is in [`reports/CellSort_AI_Mini_Project_Report.pdf`](reports/CellSort_AI_Mini_Project_Report.pdf).

## Try it

**1. Live demo (easiest):** https://sankul-dev.github.io/cellsort-ai/ → *Try the live app*. Click "Healthy cell" or "Worn cell" in the sidebar, then **Grade this cell**. The first load takes 30–60 seconds because Python starts inside your browser.

**2. Google Colab (no install):** open [`notebooks/run_in_colab.ipynb`](notebooks/run_in_colab.ipynb) in Colab and press *Run all*. It downloads the data, trains everything and shows the charts in about 2 minutes.

**3. On your own machine:**
```bash
git clone https://github.com/sankul-dev/cellsort-ai.git
cd cellsort-ai
pip install -r requirements.txt
python scripts/download_data.py      # step 1: get the data (see below)
python scripts/run_all.py            # step 2: features -> 4 models -> charts (~1 min)
pytest -q                            # 21 tests
streamlit run app/streamlit_app.py   # the web app
```
You only need step 1 and 2 if you want to rebuild everything from raw data. The processed features and the trained model are already in the repo, so **the app and the tests work straight after cloning**.

## About the data (please read before running the pipeline)

I used the **NASA Prognostics Center of Excellence – Li-ion Battery Aging Datasets**: 34 commercial 18650 cells (2 Ah rated) cycled at 4 °C, 24 °C and 43 °C with loads from 1 A to 4 A.

**I haven't uploaded the raw data to this repo** (about 60 MB, ~2,800 files). You need it **only** for `scripts/run_all.py`. Ways to get it:

1. **Automatic (recommended):** `python scripts/download_data.py` downloads the CSV version into `data/raw/` in about 20 seconds.
2. **Kaggle:** search Kaggle for *"NASA Battery Dataset"* (the CSV version with a `metadata.csv` and a `data/` folder of one CSV per test). Put it like this:
   ```
   data/raw/discharge_metadata.csv   # metadata rows where type == discharge
   data/raw/impedance_metadata.csv   # metadata rows where type == impedance
   data/raw/data/00001.csv ...        # one file per test
   ```
   (If you only have a single `metadata.csv`, save it under both names. The code filters by the `type` column.)
3. **Original source:** https://data.nasa.gov/dataset/li-ion-battery-aging-datasets (MATLAB `.mat` files; you'd need to convert them to the CSV layout above).

Cleaning I did (full numbers in `data/processed/cleaning_report.json`): 2,794 discharge tests → 2,465 after removing 25 with no capacity, 227 aborted tests (< 0.5 Ah), 4 impossible values (> 2.1 Ah for a 2 Ah cell) and 73 with no earlier impedance test.

## What's in the repo

```
app/streamlit_app.py      the web app
src/cellsort/             data cleaning, quick-test features, models, grading rules, charts
scripts/                  download_data.py, run_all.py
tests/                    21 pytest tests (rules, features, model)
notebooks/                Colab notebook that runs everything
data/processed/           features.csv, results, per-battery errors (raw data is not committed)
models/                   trained Random Forest
reports/                  project report (PDF + Word) and figures
docs/                     the GitHub Pages site and the in-browser live app
```

## Limitations

I'd rather be upfront about these:
- These are lab 18650 cells, not real EV modules or packs.
- My "2-minute test" is the start of a full lab discharge, not a separate pulse test.
- SoH was measured at whatever temperature the cell was tested at, so cells tested at 4 °C look weaker than they'd be at room temperature.
- I haven't validated it on real retired cells yet.

## What I want to do next

- Test it on real retired cells (handled only by trained staff at a recycling facility).
- Add the CALCE, Oxford and MIT–Stanford datasets to cover more chemistries.
- Design a proper 30-second pulse test instead of borrowing the start of a full discharge.
- Add a small language model that explains each grade in plain words for operators.

## References

- B. Saha and K. Goebel, *Battery Data Set*, NASA Prognostics Data Repository, NASA Ames Research Center.
- L. Breiman, *Random Forests*, Machine Learning 45, 2001.
- NITI Aayog (2022), *Advanced Chemistry Cell Battery Reuse and Recycling Market in India*.
- MoEFCC, *Battery Waste Management Rules, 2022*.

---

Made by **Sankul Dwivedi** · [LinkedIn](https://www.linkedin.com/in/sankul-dwivedi) · MIT licence. Feedback and suggestions are very welcome. Open an issue.
