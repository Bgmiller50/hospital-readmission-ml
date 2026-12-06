# Project Report: 30-Day Hospital Readmission Prediction

**Author:** Barrington Miller  
**Repository:** [github.com/Bgmiller50/hospital-readmission-ml](https://github.com/Bgmiller50/hospital-readmission-ml)

---

## 1. Executive Summary

This project analyzes **101,766 diabetes-related hospital encounters** from 130 US hospitals to predict **30-day readmission**. The workflow combines SQL cohort analytics, exploratory analysis, and supervised classification with leakage-safe preprocessing.

**Key result:** Random Forest achieved **ROC-AUC 0.682** on the held-out test set. Readmission is a harder, imbalanced problem than single-center clinical screening — the model prioritizes catching readmissions (69.7% sensitivity) at the cost of precision.

> ⚠️ Not validated for operational hospital deployment.

---

## 2. Problem & Stakeholders

### Problem
30-day readmissions are a major quality and cost metric for hospitals and payers. Identifying high-risk discharges supports care management outreach, medication reconciliation, and follow-up scheduling.

### Stakeholders
- **Hospital operations** — length of stay, specialty-level readmit rates
- **Payer analytics** — utilization patterns by primary payer
- **Data science** — reproducible SQL + ML pipeline on real administrative data

---

## 3. Data

| Item | Detail |
|------|--------|
| Source | UCI Diabetes 130-US Hospitals (1999–2008) |
| Encounters | 101,766 |
| Features | 24 (9 numeric + 15 categorical) |
| 30-day readmit rate | 11.2% |
| Median length of stay | 4 days |

---

## 4. Methodology

```
UCI zip → clean & feature engineer → EDA → SQL analytics (DuckDB)
    → train/test split (80/20, stratified) → LR vs RF with 5-fold CV
    → ROC/calibration evaluation → feature importance + threshold analysis
```

### Modeling choices
- **Preprocessing:** median imputation + scaling (numeric); most-frequent + one-hot (categorical)
- **Class imbalance:** `class_weight="balanced"`
- **ICD simplification:** diagnosis codes grouped to chapter level
- **Specialty grouping:** top 15 specialties retained, remainder → Other

---

## 5. SQL Analytics Highlights

| Query | Finding |
|-------|---------|
| Demographics | Readmission rates relatively stable across race/gender (~11%) |
| Payer utilization | Higher prior ED/inpatient utilization correlates with readmit risk |
| Length of stay | Longer stays associated with higher readmission rates |

Full results: `reports/sql_analytics.json`

---

## 6. Model Results

| Model | Test ROC-AUC | 5-Fold CV |
|-------|--------------|-----------|
| Logistic Regression | 0.672 | 0.663 |
| **Random Forest** | **0.682** | **0.671** |

### Metrics at Youden threshold (0.31)

| Metric | Value |
|--------|-------|
| Sensitivity | 69.7% |
| Specificity | 56.9% |
| PPV | 16.9% |
| NPV | 93.7% |

### Top drivers
1. Number of lab procedures
2. Number of medications
3. Discharge disposition
4. Prior inpatient visits
5. Length of stay

---

## 7. Recommendations

1. **Target care management** at patients with high prior utilization and long index stays.
2. **Do not use default threshold for automated flags** — tune to your false-alarm tolerance.
3. **Add social determinants and post-discharge follow-up data** for model v2.

---

## 8. Limitations

- Modest discrimination (ROC-AUC ~0.68) — suitable for prioritizing outreach, not confident individual predictions
- Administrative data only — no clinical notes or labs beyond summary fields
- Single condition cohort (diabetes)
- Class imbalance limits precision at screening-style thresholds (PPV 16.9%)
- 1999–2008 data — temporal and coding drift
- Random encounter-level split — repeat patients can appear in both train and test, so test metrics may be slightly optimistic
- No external validation on another hospital system

---

## 9. Reproducibility

```bash
make setup
make pipeline
make test
```

**Barrington Miller** — [GitHub](https://github.com/Bgmiller50) · barringtonmiller55@gmail.com
