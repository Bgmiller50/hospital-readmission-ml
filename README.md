# Hospital 30-Day Readmission Prediction

[![CI](https://github.com/Bgmiller50/hospital-readmission-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Bgmiller50/hospital-readmission-ml/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)]()
[![SQL](https://img.shields.io/badge/SQL-DuckDB-blue)]()

> End-to-end healthcare analytics pipeline on 101K+ hospital encounters: SQL cohort analysis → EDA → readmission classification → interpretation.

**Author:** [Barrington Miller](https://github.com/Bgmiller50) — M.S. Data Science · B.S. Pharmacy

⚠️ **Disclaimer:** Not validated for operational hospital deployment.

---

## Pipeline overview

| Stage | Module | Output |
|-------|--------|--------|
| 1. Data ingestion | `src/load_data.py` | 101,766 cleaned encounters |
| 2. EDA | `src/eda.py` | Summary JSON + 5 figures |
| 3. SQL analytics | `src/analytics.py` + `sql/` | Cohort metrics via DuckDB |
| 4. Training | `src/train.py` | LR vs RF with 5-fold CV |
| 5. Evaluation | `src/evaluate.py` | ROC, calibration, clinical metrics |
| 6. Interpretation | `src/interpret.py` | Feature importance + thresholds |
| 7. Orchestration | `src/run_pipeline.py` | One-command run |

---

## Results

| Metric | Value |
|--------|-------|
| Encounters | **101,766** |
| 30-day readmit rate | **11.2%** |
| Best model | Random Forest |
| Test ROC-AUC | **0.682** |
| 5-fold CV ROC-AUC | **0.671** |
| Sensitivity (Youden) | **69.7%** |

<p align="center">
  <img src="reports/figures/roc_curve.png" width="32%" alt="ROC curve" />
  <img src="reports/figures/readmit_by_specialty.png" width="32%" alt="Readmit by specialty" />
  <img src="reports/figures/feature_importance.png" width="32%" alt="Feature importance" />
</p>

<p align="center">
  <img src="reports/figures/los_by_readmission.png" width="48%" alt="Length of stay" />
  <img src="reports/figures/threshold_sensitivity.png" width="48%" alt="Threshold sensitivity" />
</p>

📄 [reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md) · 📓 [notebooks/01_end_to_end_analysis.ipynb](notebooks/01_end_to_end_analysis.ipynb)

---

## Quick start

```bash
git clone https://github.com/Bgmiller50/hospital-readmission-ml.git
cd hospital-readmission-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make pipeline
```

---

## Project structure

```
hospital-readmission-ml/
├── sql/                          # Cohort SQL queries (DuckDB)
├── docs/DATA_DICTIONARY.md
├── notebooks/
├── reports/
├── src/
│   ├── load_data.py
│   ├── eda.py
│   ├── analytics.py              # SQL layer
│   ├── train.py
│   ├── evaluate.py
│   ├── interpret.py
│   └── run_pipeline.py
├── tests/
└── Makefile
```

---

## Why this project

- **Healthcare operations** — readmission is a core hospital quality metric
- **Scale** — 100K+ rows vs. smaller clinical ML demos
- **SQL + Python** — mirrors real analyst workflows (DuckDB + scikit-learn)
- **Honest metrics** — imbalanced outcome with realistic ROC-AUC (~0.68)

---

## Limitations

- **Modest discrimination.** A test ROC-AUC of ~0.68 is typical for readmission prediction from administrative data, but it means the model ranks risk only moderately better than chance. It is useful for prioritizing outreach, not for confident individual predictions.
- **Low precision.** With an 11.2% base rate, the Youden threshold catches 69.7% of readmissions but only 16.9% of flagged patients are actually readmitted (PPV), so most alerts are false alarms.
- **Limited signal in the data.** Administrative fields only: no clinical notes, vitals, detailed labs, social determinants, or post-discharge follow-up — the factors that often drive readmission.
- **Narrow, dated cohort.** Diabetic encounters from 130 US hospitals in 1999–2008; coding practices and care patterns have changed since, and results may not transfer to other populations.
- **Encounter-level split.** Patients can appear in both train and test sets, which may make the test metrics slightly optimistic.
- **Not externally validated** and not calibrated for any specific hospital's workflow.

---

## More projects

- [Heart Disease Prediction](https://github.com/Bgmiller50/heart-disease-ml)
- [Customer Churn Prediction](https://github.com/Bgmiller50/customer-churn-ml)
- [Bike Demand Forecasting](https://github.com/Bgmiller50/bike-demand-forecasting)

---

## Contact

**Barrington Miller** — Austin, TX · barringtonmiller55@gmail.com · [GitHub](https://github.com/Bgmiller50)
