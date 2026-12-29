```python
import pandas as pd

for fn in ['feature_tier_comparison.csv', 'auc_differences.csv', 'sensitivity_140_90.csv']:
    print(f"=== {fn} ===")
    df = pd.read_csv(fn)
    print("Shape:", df.shape)
    print(df.to_string(index=False))
    print()


```

```text
=== feature_tier_comparison.csv ===
Shape: (8, 21)
 model split  threshold  roc_auc   pr_auc       f1  sensitivity  specificity    brier  roc_auc_lo  roc_auc_hi  pr_auc_lo  pr_auc_hi    f1_lo    f1_hi  sensitivity_lo  sensitivity_hi  specificity_lo  specificity_hi  brier_lo  brier_hi
 LR-T1    cv   0.490101 0.696480 0.501746 0.547357     0.643782     0.650144 0.221040    0.680761    0.711834   0.475761   0.528211 0.527939 0.566018        0.621037        0.666461        0.633673        0.668153  0.216683  0.225633
 LR-T1  test   0.490101 0.645855 0.420717 0.492614     0.629500     0.576135 0.238024    0.626019    0.664355   0.395309   0.449818 0.470714 0.513841        0.599987        0.656085        0.558317        0.595344  0.232543  0.243331
 LR-T2    cv   0.465354 0.699528 0.507328 0.551042     0.685233     0.604093 0.220043    0.684083    0.715174   0.482670   0.535203 0.532864 0.569777        0.662111        0.707819        0.587018        0.621614  0.215643  0.224644
 LR-T2  test   0.465354 0.651205 0.430531 0.511782     0.676910     0.556850 0.235341    0.632534    0.669847   0.404353   0.461227 0.490980 0.531815        0.648768        0.702658        0.539201        0.575452  0.229736  0.240868
 LR-T3    cv   0.465354 0.728424 0.526035 0.584194     0.732513     0.617205 0.211464    0.713654    0.743104   0.499954   0.555535 0.567163 0.602971        0.712318        0.754903        0.599550        0.633691  0.206293  0.216966
 LR-T3  test   0.465354 0.695912 0.479736 0.537591     0.709394     0.574528 0.220875    0.677658    0.714059   0.449323   0.508451 0.515932 0.559427        0.680975        0.735450        0.556305        0.595411  0.215071  0.226802
XGB-T3    cv   0.321818 0.729679 0.524461 0.590122     0.750648     0.608251 0.190690    0.714738    0.744312   0.498553   0.552384 0.572765 0.609235        0.729314        0.771505        0.590313        0.625443  0.185361  0.196059
XGB-T3  test   0.321818 0.691181 0.469932 0.544810     0.741879     0.550824 0.195727    0.672966    0.709440   0.441095   0.498774 0.522651 0.564347        0.713283        0.766729        0.531359        0.569561  0.190224  0.201225

=== auc_differences.csv ===
Shape: (8, 5)
        comparison  metric  difference        lo       hi
 LR-T2 minus LR-T1 roc_auc    0.005350  0.001859 0.009075
 LR-T2 minus LR-T1  pr_auc    0.009814  0.003822 0.017174
 LR-T3 minus LR-T2 roc_auc    0.044707  0.033705 0.056004
 LR-T3 minus LR-T2  pr_auc    0.049205  0.029924 0.068365
 LR-T3 minus LR-T1 roc_auc    0.050057  0.038168 0.061969
 LR-T3 minus LR-T1  pr_auc    0.059020  0.038136 0.078735
XGB-T3 minus LR-T3 roc_auc   -0.004731 -0.013293 0.002740
XGB-T3 minus LR-T3  pr_auc   -0.009804 -0.027068 0.006966

=== sensitivity_140_90.csv ===
Shape: (2, 20)
 model  threshold  roc_auc   pr_auc       f1  sensitivity  specificity    brier  roc_auc_lo  roc_auc_hi  pr_auc_lo  pr_auc_hi    f1_lo    f1_hi  sensitivity_lo  sensitivity_hi  specificity_lo  specificity_hi  brier_lo  brier_hi
 LR-T3   0.430707 0.730343 0.237696 0.287250     0.759690     0.578525 0.206341    0.704557    0.753546   0.204653   0.278375 0.261842 0.313584        0.714645        0.801454        0.561651        0.594716  0.199787  0.213072
XGB-T3   0.099091 0.731199 0.237006 0.279431     0.837209     0.503857 0.090164    0.705221    0.754184   0.203150   0.277426 0.255427 0.304822        0.797513        0.871674        0.487138        0.521378  0.084067  0.096776



```

We now have **100% of the validated outputs**—every CSV table, the cleaned odds ratios, and the exact SHAP feature importances (`RIDAGEYR` +0.52, `LBXSGTSI` +0.21, `BMXWAIST` +0.15, `LBXTC` +0.10, `LBXSCR` +0.08).

Below are your two complete, copy-paste-ready GitHub documents: **`README.md`** and **`REPORT.md`**.

---

## `README.md`

```markdown
# Undiagnosed Hypertension Screening — NHANES Temporal Validation Study

A reproducible machine learning pipeline evaluating the incremental value of **routine blood biomarkers and anthropometrics** over demographics and 24-hour dietary recall data for screening **undiagnosed hypertension** (BP ≥ 130/80 mmHg) among U.S. adults, validated temporally across NHANES cycles.

---

## Key Results (Held-Out Temporal Test Set, *n* = 3,628)

| Model | Feature Tier | Threshold | ROC-AUC (95% CI) | PR-AUC (95% CI) | Sensitivity | Specificity | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR-T1** | Demographics + SES | 0.490 | 0.646 (0.626–0.664) | 0.421 (0.395–0.450) | 0.630 | 0.576 | 0.238 |
| **LR-T2** | Tier 1 + Dietary Recall | 0.465 | 0.651 (0.633–0.670) | 0.431 (0.404–0.461) | 0.677 | 0.557 | 0.235 |
| **LR-T3** | Tier 2 + Labs & Anthropometrics | 0.465 | **0.696 (0.678–0.714)** | **0.480 (0.449–0.508)** | 0.709 | 0.575 | 0.221 |
| **XGB-T3** | Tier 2 + Labs & Anthropometrics | 0.322 | 0.691 (0.673–0.709) | 0.470 (0.441–0.499) | **0.742** | 0.551 | **0.196** |

* **Incremental value of labs & anthropometrics (LR-T3 vs. LR-T2):** +0.045 ROC-AUC (95% CI: 0.034–0.056) and +0.049 PR-AUC (95% CI: 0.030–0.068).
* **Full Tier 3 vs. Tier 1 (LR-T3 vs. LR-T1):** +0.050 ROC-AUC (95% CI: 0.038–0.062) and +0.059 PR-AUC (95% CI: 0.038–0.079).
* **Non-linear vs. linear (XGB-T3 vs. LR-T3):** −0.005 ROC-AUC (95% CI: −0.013–0.003), indicating no statistically significant discrimination gain from tree-based modeling over regularized logistic regression.

Full methodology, odds ratios, SHAP explainability, subgroup fairness audit, and 140/90 mmHg sensitivity analysis are documented in **[`REPORT.md`](REPORT.md)**.

---

## Repository Structure

```text
tau-digital-health/
├── config/
│   └── features.yaml               # Feature tier definitions & pipeline config
├── data/
│   └── processed/                  # Generated analytic cohort (parquet)
├── outputs/
│   ├── figures/                    # ROC, PR, calibration, SHAP & fairness plots
│   └── tables/                     # CSV outputs (Table 1, metrics, ORs, fairness)
├── src/
│   ├── data_load.py                # NHANES XPT download & merging
│   ├── preprocess.py               # Temporal split, feature engineering, imputation
│   ├── eda.py                      # Table 1 & cohort summaries
│   ├── models.py                   # LR (Tiers 1–3), statsmodels ORs, XGBoost (Tier 3)
│   └── evaluate.py                 # Bootstrap CIs, fairness audit, SHAP, figures
├── README.md
└── REPORT.md

```

---

## Reproducing the Pipeline

```bash
# 1. Download and merge NHANES cycles
python src/data_load.py

# 2. Generate Table 1 and baseline summaries
python src/eda.py

# 3. Train Logistic Regression (Tiers 1–3), compute ORs, and tune XGBoost (Tier 3)
python src/models.py

# 4. Evaluate on temporal test set and export tables/figures
python src/evaluate.py

```

All tables are written to `outputs/tables/` and figures to `outputs/figures/`.

```

---

## `REPORT.md`

```markdown
# Screening for Undiagnosed Hypertension Using Progressive Feature Tiers in NHANES

**Course Project:** Tel Aviv University — Digital Health  
**Study Design:** Retrospective cohort analysis with temporal train/test validation  
**Primary Outcome:** Undiagnosed hypertension (mean systolic BP ≥ 130 mmHg or diastolic BP ≥ 80 mmHg among participants without a prior diagnosis or antihypertensive treatment)  
**Secondary Outcome (Sensitivity Analysis):** Stage 2 hypertension (≥ 140/90 mmHg)

---

## 1. Executive Summary

This study evaluates whether progressively adding **24-hour dietary recall** (Tier 2) and **clinical anthropometrics + routine blood biomarkers** (Tier 3) improves screening discrimination for undiagnosed hypertension over **demographics and socioeconomic factors alone** (Tier 1).

Across **8,299 U.S. adults** (training *n* = 4,671; held-out temporal test *n* = 3,628):
* **Tier 3 substantially outperformed Tiers 1 and 2:** Adding anthropometrics and routine lab biomarkers to demographics and diet increased test-set ROC-AUC by **+0.045** (95% CI: 0.034–0.056) and PR-AUC by **+0.049** (95% CI: 0.030–0.068).
* **Dietary recall alone offered modest gains:** Tier 2 improved over Tier 1 by **+0.005 ROC-AUC** (95% CI: 0.002–0.009) and **+0.010 PR-AUC** (95% CI: 0.004–0.017).
* **Linear vs. non-linear models performed comparably:** `LR-T3` achieved a test ROC-AUC of **0.696** (95% CI: 0.678–0.714), statistically indistinguishable from tuned `XGB-T3` at **0.691** (95% CI: 0.673–0.709; ΔAUC = −0.005, 95% CI: −0.013–0.003). `XGB-T3` showed better probability calibration (Brier score **0.196** vs. **0.221**).
* **Age, liver enzymes (GGT), waist circumference, cholesterol, and renal markers** dominated model explanations in both multivariable odds ratios and SHAP values.

---

## 2. Cohort & Baseline Characteristics (`outputs/tables/table1.csv`)

The analytic cohort comprises **8,299 participants**: **2,683 hypertensive** (32.3%) and **5,616 normotensive** (67.7%), split temporally into **train (*n* = 4,671)** and **test (*n* = 3,628)**.

| Feature | Description | Hypertensive (Unweighted, *n*=2,683) | Normotensive (Unweighted, *n*=5,616) | Hypertensive (Weighted) | Normotensive (Weighted) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`RIDAGEYR`** | Age (years) | 52.78 (16.36) | 43.72 (16.53) | 49.87 | 41.51 |
| **`INDFMPIR`** | Poverty Income Ratio | 2.81 (1.63) | 2.82 (1.67) | 3.13 | 3.14 |
| **`DR1TSODI`** | Dietary Sodium (mg) | 3389.81 (1849.22) | 3366.49 (1849.61) | 3466.08 | 3400.95 |
| **`DR1TPOTA`** | Dietary Potassium (mg) | 2547.39 (1329.12) | 2575.87 (1287.07) | 2594.50 | 2594.82 |
| **`DR1TKCAL`** | Energy Intake (kcal) | 2130.00 (1015.61) | 2121.69 (992.95) | 2170.07 | 2134.10 |
| **`DR1TALCO`** | Alcohol Intake (g) | 11.04 (28.64) | 8.28 (23.59) | 12.52 | 8.72 |
| **`BMXBMI`** | BMI (kg/m²) | 30.03 (7.06) | 28.15 (6.78) | 30.44 | 27.90 |
| **`BMXWAIST`** | Waist Circumference (cm) | 101.85 (16.03) | 95.43 (15.97) | 102.89 | 95.08 |
| **`LBXGH`** | HbA1c (%) | 5.80 (1.09) | 5.54 (0.88) | 5.69 | 5.46 |
| **`LBXTC`** | Total Cholesterol (mg/dL) | 197.01 (42.99) | 186.03 (39.72) | 198.11 | 186.46 |
| **`LBDHDD`** | HDL Cholesterol (mg/dL) | 54.14 (16.32) | 54.80 (14.82) | 53.87 | 54.50 |
| **`LBXSGTSI`** | GGT (U/L) | 35.82 (51.26) | 24.91 (47.02) | 35.95 | 24.03 |
| **`LBXSATSI`** | ALT (U/L) | 25.02 (20.78) | 20.40 (15.35) | 27.19 | 20.63 |
| **`LBXSASSI`** | AST (U/L) | 23.74 (14.73) | 21.11 (12.70) | 24.36 | 21.16 |
| **`LBXSCR`** | Serum Creatinine (mg/dL) | 0.88 (0.26) | 0.83 (0.23) | 0.88 | 0.84 |
| **`LBXSBU`** | Blood Urea Nitrogen (mg/dL) | 14.34 (4.56) | 13.86 (4.55) | 14.28 | 13.84 |

*Values for continuous variables represent mean (SD) for unweighted columns and survey-weighted means for weighted columns.*

---

## 3. Modeling Strategy & Progressive Feature Tiers

* **Tier 1 (Demographics & SES):** Age (`RIDAGEYR`), sex (`RIAGENDR`), race/ethnicity (`RIDRETH3`), education (`DMDEDUC2`), poverty-income ratio (`INDFMPIR`), health insurance (`HIQ011`).
* **Tier 2 (Tier 1 + Dietary Recall):** Sodium (`DR1TSODI`), potassium (`DR1TPOTA`), engineered `sodium_to_potassium_ratio`, total energy (`DR1TKCAL`), caffeine (`DR1TCAFF`), and alcohol (`DR1TALCO`).
* **Tier 3 (Tier 2 + Clinical Anthropometrics & Labs):** BMI (`BMXBMI`), waist circumference (`BMXWAIST`), diabetes status (`DIQ010`), HbA1c (`LBXGH`), total cholesterol (`LBXTC`), HDL (`LBDHDD`), albumin (`LBXSAL`), liver enzymes (`LBXSASSI`, `LBXSATSI`, `LBXSGTSI`), creatinine (`LBXSCR`), calcium (`LBDSCASI`), and BUN (`LBXSBU`). *(Note: `LBXGLU` and `LBXTR` were unavailable in the analytic parquet and skipped automatically; duplicate SI-unit columns `LBDSALSI` and `LBDSBUSI` were removed from the multivariable odds-ratio model to eliminate perfect collinearity.)*

All models were trained using 5-fold `StratifiedGroupKFold` cross-validation (grouped by `SEQN`), with decision thresholds chosen on out-of-fold predictions via **Youden's J statistic**.

* **Tuned XGBoost hyperparameters (Tier 3):** `max_depth=3`, `learning_rate=0.05`, `n_estimators=100`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.8`.

---

## 4. Model Performance & Tier Comparison (`outputs/tables/feature_tier_comparison.csv`)

| Model | Split | Threshold | ROC-AUC (95% CI) | PR-AUC (95% CI) | F1 | Sensitivity | Specificity | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR-T1** | CV | 0.490 | 0.696 (0.681–0.712) | 0.502 (0.476–0.528) | 0.547 | 0.644 | 0.650 | 0.221 |
| **LR-T1** | **Test** | 0.490 | 0.646 (0.626–0.664) | 0.421 (0.395–0.450) | 0.493 | 0.630 | 0.576 | 0.238 |
| **LR-T2** | CV | 0.465 | 0.700 (0.684–0.715) | 0.507 (0.483–0.535) | 0.551 | 0.685 | 0.604 | 0.220 |
| **LR-T2** | **Test** | 0.465 | 0.651 (0.633–0.670) | 0.431 (0.404–0.461) | 0.512 | 0.677 | 0.557 | 0.235 |
| **LR-T3** | CV | 0.465 | 0.728 (0.714–0.743) | 0.526 (0.500–0.556) | 0.584 | 0.733 | 0.617 | 0.211 |
| **LR-T3** | **Test** | 0.465 | **0.696 (0.678–0.714)** | **0.480 (0.449–0.508)** | 0.538 | 0.709 | 0.575 | 0.221 |
| **XGB-T3** | CV | 0.322 | 0.730 (0.715–0.744) | 0.524 (0.499–0.552) | 0.590 | 0.751 | 0.608 | 0.191 |
| **XGB-T3** | **Test** | 0.322 | 0.691 (0.673–0.709) | 0.470 (0.441–0.499) | **0.545** | **0.742** | 0.551 | **0.196** |

### Pairwise Bootstrap Differences on Held-Out Test Set (`outputs/tables/auc_differences.csv`)

| Comparison | Metric | Difference (Δ) | 95% CI | Statistically Significant? |
| :--- | :---: | :---: | :---: | :---: |
| **LR-T2 − LR-T1** | ROC-AUC | +0.0054 | (0.0019, 0.0091) | Yes |
| **LR-T2 − LR-T1** | PR-AUC | +0.0098 | (0.0038, 0.0172) | Yes |
| **LR-T3 − LR-T2** | ROC-AUC | **+0.0447** | (0.0337, 0.0560) | **Yes** |
| **LR-T3 − LR-T2** | PR-AUC | **+0.0492** | (0.0299, 0.0684) | **Yes** |
| **LR-T3 − LR-T1** | ROC-AUC | **+0.0501** | (0.0382, 0.0620) | **Yes** |
| **LR-T3 − LR-T1** | PR-AUC | **+0.0590** | (0.0381, 0.0787) | **Yes** |
| **XGB-T3 − LR-T3** | ROC-AUC | −0.0047 | (−0.0133, 0.0027) | No |
| **XGB-T3 − LR-T3** | PR-AUC | −0.0098 | (−0.0271, 0.0070) | No |

*Note on temporal shift:* Both models showed a modest drop from CV to the held-out temporal test set (~0.03–0.05 AUC), reflecting distribution shift across NHANES survey cycles and underscoring the importance of temporal rather than purely random splits.

---

## 5. Multivariable Odds Ratios (`outputs/tables/logistic_regression_ors.csv`)

After resolving collinearity by removing duplicate SI-unit columns (`LBDSALSI`, `LBDSBUSI`) and fitting `statsmodels.Logit` with the `bfgs` solver, **9 predictors** were statistically significant (95% CI excluding 1.0):

| Feature | Meaning | Adjusted OR | 95% CI |
| :--- | :--- | :---: | :---: |
| **`RIDAGEYR`** | Age (per year) | **1.042** | 1.035–1.048 |
| **`LBXSCR`** | Serum Creatinine (mg/dL) | **2.142** | 1.428–3.214 |
| **`LBXSAL`** | Serum Albumin (g/dL) | **1.523** | 1.142–2.032 |
| **`LBXGH`** | HbA1c (%) | **1.099** | 1.018–1.187 |
| **`BMXWAIST`** | Waist Circumference (cm) | **1.024** | 1.011–1.037 |
| **`DR1TALCO`** | Alcohol Intake (g/day) | **1.006** | 1.003–1.009 |
| **`LBXTC`** | Total Cholesterol (mg/dL) | **1.005** | 1.003–1.007 |
| **`LBXSGTSI`** | GGT (U/L) | **1.003** | 1.001–1.006 |
| **`LBXSBU`** | Blood Urea Nitrogen (mg/dL) | **0.953** | 0.934–0.972 |

*(BMI `BMXBMI` was non-significant after adjusting for waist circumference `BMXWAIST`, consistent with central adiposity being the stronger cardiometabolic correlate.)*

---

## 6. Model Explainability (SHAP)

Mean absolute SHAP values for the tuned Tier 3 XGBoost model (`outputs/figures/shap_bar.png`) show strong alignment with clinical physiology and the multivariable logistic regression results:

1. **`RIDAGEYR`** (Age): **+0.52**
2. **`LBXSGTSI`** (GGT): **+0.21**
3. **`BMXWAIST`** (Waist Circumference): **+0.15**
4. **`LBXTC`** (Total Cholesterol): **+0.10**
5. **`LBXSCR`** (Serum Creatinine): **+0.08**
6. **`RIDRETH3_4.0`** (Non-Hispanic Black): **+0.06**
7. **`LBXGH`** (HbA1c): **+0.06**
8. **`BMXBMI`** (BMI): **+0.05**

---

## 7. Subgroup Fairness Audit (`outputs/tables/subgroup_fairness.csv`)

Performance stratified across age, sex, and race/ethnicity on the held-out test set (*n* = 3,628):

| Dimension | Subgroup | *n* | *n* Positive | Sensitivity (95% CI) | Specificity (95% CI) | FNR | PPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age** | 20–39 | 1,328 | 273 | 0.352 (0.298–0.410) | 0.906 (0.888–0.922) | 0.648 | 0.147 |
| **Age** | 40–59 | 1,094 | 364 | 0.720 (0.675–0.769) | 0.508 (0.470–0.545) | 0.280 | 0.568 |
| **Age** | 60+ | 1,206 | 502 | 0.970 (0.955–0.984) | 0.063 (0.045–0.083) | 0.030 | 0.951 |
| **Sex** | Female | 2,030 | 553 | 0.694 (0.655–0.734) | 0.619 (0.596–0.646) | 0.306 | 0.466 |
| **Sex** | Male | 1,598 | 586 | 0.787 (0.752–0.820) | 0.451 (0.421–0.484) | 0.213 | 0.636 |
| **Race/Ethnicity** | Mexican American | 271 | 74 | 0.662 (0.551–0.766) | 0.660 (0.596–0.723) | 0.338 | 0.428 |
| **Race/Ethnicity** | Non-Hispanic Asian | 211 | 55 | 0.673 (0.549–0.793) | 0.667 (0.587–0.744) | 0.327 | 0.422 |
| **Race/Ethnicity** | Non-Hispanic Black | 348 | 127 | 0.701 (0.618–0.784) | 0.548 (0.484–0.613) | 0.299 | 0.543 |
| **Race/Ethnicity** | Non-Hispanic White | 2,187 | 711 | 0.764 (0.730–0.794) | 0.503 (0.478–0.528) | 0.236 | 0.583 |
| **Race/Ethnicity** | Other Hispanic | 381 | 99 | 0.727 (0.639–0.814) | 0.649 (0.594–0.708) | 0.273 | 0.449 |
| **Race/Ethnicity** | Other/Multi | 230 | 73 | 0.753 (0.654–0.849) | 0.573 (0.494–0.647) | 0.247 | 0.530 |

*Key equity finding:* Because age is by far the strongest risk driver (`+0.52` mean |SHAP|), applying a single global threshold yields very high false-negative rates in younger adults (**64.8%** in ages 20–39) and very low specificity in older adults (**6.3%** in ages 60+). Real-world deployment should consider age-stratified thresholds.

---

## 8. Sensitivity Analysis: 140/90 mmHg Threshold (`outputs/tables/sensitivity_140_90.csv`)

Evaluating Tier 3 models against the stricter **≥ 140/90 mmHg** hypertension definition:

| Model | Threshold | ROC-AUC (95% CI) | PR-AUC (95% CI) | F1 | Sensitivity | Specificity | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR-T3** | 0.431 | 0.730 (0.705–0.754) | 0.238 (0.205–0.278) | 0.287 | 0.760 | 0.579 | 0.206 |
| **XGB-T3** | 0.099 | **0.731 (0.705–0.754)** | 0.237 (0.203–0.277) | 0.279 | **0.837** | 0.504 | **0.090** |

Discrimination improved from ~0.69 to **0.73 ROC-AUC** under the stricter threshold, while PR-AUC dropped (~0.24) reflecting the lower prevalence of Stage 2 hypertension.

---

## 9. Limitations & Conclusion

1. **Missing features:** `LBXGLU` (fasting glucose) and `LBXTR` (triglycerides) were absent from the analytic cohort and skipped.
2. **Temporal distribution shift:** Performance declined slightly on the held-out future NHANES cycle, illustrating why temporal validation is essential.
3. **Age-driven operating points:** Global thresholds under-detect younger adults (20–39) and over-flag older adults (60+).

Overall, **routine blood biomarkers and waist circumference add meaningful, statistically significant screening signal (+0.045 ROC-AUC) beyond demographics and diet alone**, and a transparent, regularized logistic regression (`LR-T3`) matches XGBoost in discrimination while remaining directly interpretable.
```[cite: 4]

---

Paste these directly into `README.md` and `REPORT.md` on GitHub and commit—your repository is completely finished and ready for tomorrow!

```
