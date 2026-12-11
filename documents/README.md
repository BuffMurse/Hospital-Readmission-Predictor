# The Ones Who Come Back: Predicting 30-Day Hospital Readmission for Diabetic Patients

**Team:** Benjamin McNeal, Dat Nguyen
**Course:** AAI 980 — Machine Learning I, Applied Artificial Intelligence, University of Oklahoma (Dr. Ahmed Ashraf Butt)

## Problem statement

About one in five Medicare patients is back in a hospital within 30 days of discharge. Since 2013, the Hospital Readmissions Reduction Program has penalized hospitals with too many readmissions. Hospitals have limited follow-up resources: a nurse's call, an early clinic slot, a medication review.

**Question:** using only what is in a diabetic patient's record at discharge, can a model flag who will be readmitted within 30 days, so those resources go to the right patients?

The outcome is rare (about 1 encounter in 9), and a missed readmission costs more than an unnecessary follow-up call. Our primary metric is therefore **recall on the readmitted class**, reported alongside precision, F1, ROC-AUC, PR-AUC and confusion matrices.

## Dataset

| | |
|---|---|
| **Name** | Diabetes 130-US Hospitals for Years 1999–2008 |
| **Source** | UCI Machine Learning Repository — https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008 |
| **Creators / DOI** | Clore, Cios, DeShazo & Strack (2014), https://doi.org/10.24432/C5230J |
| **License** | Creative Commons Attribution 4.0 International (CC BY 4.0) |
| **Size** | 101,766 inpatient encounters, 71,518 patients, 50 columns |
| **Target** | `readmitted == "<30"` → 1; `">30"` and `"NO"` → 0 (11.16% positive) |

Each encounter includes demographics, coded admission/discharge fields, prior-year visit counts, in-stay lab/procedure/medication counts, three ICD-9 diagnoses, HbA1c and glucose results, and 23 diabetes-medication columns. Missing values are coded as `?`. Note that `"None"` in `A1Cresult` and `max_glu_serum` means *test not performed*, not missing.

**Study population:** we removed 2,423 encounters that ended in death or hospice discharge (these patients cannot be readmitted), plus 3 records with invalid gender. That leaves **99,340 encounters from 69,987 patients, 11.39% readmitted**.

## Approach

1. **Exploration (M1–M2):** missing-value audit, class balance, distributions, outliers, correlations, leakage review, and the metric commitment.
2. **One split, made first (M3):** 80/20 `StratifiedGroupKFold` (k = 5, seed 42), grouped by `patient_nbr` and stratified on the target. 79,473 train and 19,867 test encounters, 0 shared patients, 11.39% positive on both sides.
3. **One preprocessing pipeline (`src/preprocessing.py`), fit on training data only:**
   - IDs removed; ID-coded fields (admission type, admission source, discharge disposition) treated as categories; age bands converted to midpoints.
   - ICD-9 codes grouped into 9 clinical chapters (Strack et al., 2014); categories under 1% of training rows pooled; near-constant columns dropped. **2,381 → 131 features.**
   - No outlier rows removed; `log1p` applied to the 5 count features with training skew > 2.
   - Engineered features: total prior visits, medications per day, labs per day, prior-admission flag.
4. **Modeling (M4):** four models from three families — logistic regression (linear), linear SVM (margin-based), random forest and histogram gradient boosting (tree-based) — all with balanced class weights. All are evaluated on the same 5 patient-grouped, stratified folds and compared against a majority-class baseline.
5. **Model selection:** recall alone rewards flagging everyone. We therefore compared and tuned models on **PR-AUC**, then set the decision threshold to reach our **70% recall** target using out-of-fold predictions. The top two models were tuned with `GridSearchCV` inside the training folds.
6. **Test set used once,** at the end, with the model and threshold already fixed.

## Key results

**Cross-validation (training set, 5 grouped folds, mean ± SD):**

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Gradient boosting (tuned) — **final** | **0.226 ± 0.010** | **0.671 ± 0.006** |
| Random forest (tuned) | 0.223 ± 0.012 | 0.671 ± 0.007 |
| Logistic regression | 0.208 ± 0.011 | 0.665 ± 0.006 |
| Linear SVM | 0.207 ± 0.010 | 0.664 ± 0.006 |
| Majority-class baseline | 0.114 | 0.500 |

![Model comparison](figures/model_comparison.png)

**Held-out test set (used once; threshold 0.451, set for 70% recall on training data):**

| Metric | CV (train) | Test | Majority baseline (test) |
|---|---|---|---|
| Recall | 0.700 ± 0.013 | **0.708** | 0.000 |
| Precision | 0.163 ± 0.003 | 0.159 | — |
| PR-AUC | 0.226 ± 0.010 | 0.225 | 0.114 |
| ROC-AUC | 0.671 ± 0.006 | 0.665 | 0.500 |
| Accuracy | 0.556 ± 0.011 | 0.539 | 0.886 |

The model caught 1,603 of 2,263 test readmissions, with 8,505 false alarms. Every test metric falls within about 1 SD of cross-validation.

![Test confusion matrix](figures/test_confusion_matrix.png)

**What we learned from the errors:**

- **It is mostly a prior-admission detector.** Patients with 2+ prior admissions are flagged almost every time, with recall near 1.00. Patients with none have recall of only 0.46, yet they account for half of all readmissions.
- **Many "false" alarms come back.** 50% of false alarms were readmitted after day 30. Among the top 10% of risk scores, 44% returned after day 30 and 28% within it.
- **No race gap:** recall is 0.703 for Caucasian and 0.702 for African American patients. Ranking quality drops for patients aged 80+ (ROC-AUC 0.61 vs 0.75 under 40).
- **Top features are plausible, with no sign of leakage:** prior inpatient admissions (~39% of PR-AUC) and discharge disposition (~14%). Diabetes-specific columns add under 0.001 each.

![Recall by subgroup](figures/subgroup_recall.png)
![Feature importance](figures/feature_importance.png)
![What happened to the highest-risk patients](figures/top_decile_outcomes.png)

## Reproducing the results

**Requirements:** Python 3.10 or newer. Our results were produced with Python 3.13 and the versions noted in `requirements.txt`.

```bash
git clone <this repository>
cd <repository folder>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download `data.csv` from the UCI page above and save it in  `data.csv` in the repository root.
2. Run the notebooks in order, starting Jupyter from the repository root so that `from src.preprocessing import ...` works:
   - `m1_setup.ipynb` — setup and missing-value audit
   - `m2_eda.ipynb` — exploratory analysis and metric commitment
   - `preprocessing_ben_revised.ipynb` (M3) — split, pipeline, leakage audit. Its last cell checks that `src/preprocessing.py` reproduces the notebook exactly.
   - `M4_BenDat_revised.ipynb` (M4) — baseline, cross-validation, tuning, error analysis, test set.
3. Everything is seeded (`random_state=42`), so your numbers should match those above.

## Ethics and risks

- **Not a decision-maker.** The model misses about 3 in 10 readmissions and flags about half of all discharges. It should only prompt a follow-up call, with a clinician free to overrule it. It must never be used to withhold care.
- **Scores are ranks, not probabilities.** Balanced class weights inflate the scores, so a score of 0.45 does not mean a 45% risk.
- **Blind spot for first-time patients.** Patients with no prior admissions are under-flagged, and the dataset has nothing (social support, follow-up, outside visits) that would help.
- **Subgroups.** We found no meaningful gap between Caucasian and African American patients. Encounters with race not recorded have lower recall (0.58) on a small sample, and ranking is weaker for patients aged 80+. Re-audit before any real use.
- **Dated, limited data.** The records are from 1999–2008, coded in ICD-9, and come from 130 U.S. hospitals in one records warehouse. The model is not validated on ICD-10 records, children, non-diabetic patients, or readmissions outside the network. It is not risk-adjusted, so it should not be used to grade hospitals.
- **Privacy.** The dataset is de-identified. Do not join it with other data to re-identify patients.

## Who did what

| Milestone | Contribution |
|---|---|
| M1 — Setup | Ben |
| M2 — EDA | Dat drafted a plan; Ben built the working notebook |
| M3 — Preprocessing | Ben |
| M4 — Modeling | Dat built the first version; Ben rebuilt it on the full dataset with the corrected pipeline |
| Final — Slides | Dat designed the deck; Ben updated it with the corrected results |
| Final — Paper | Ben |

## References

- Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US hospitals for years 1999–2008* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
- Strack, B., et al. (2014). Impact of HbA1c measurement on hospital readmission rates. *BioMed Research International*, 2014, 781670. https://doi.org/10.1155/2014/781670
- Jencks, S. F., Williams, M. V., & Coleman, E. A. (2009). Rehospitalizations among patients in the Medicare fee-for-service program. *NEJM*, 360(14), 1418–1428.
