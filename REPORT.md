# Screening for Undiagnosed Hypertension Using Progressive Feature Tiers in NHANES 2017–2023

**Course Project:** Tel Aviv University — Digital Health  
**Team:** Nicole Tesla Kreimer, Erna Jiraskova, Pavel Eidelman  
**Study Design:** Retrospective cohort analysis with temporal train/test validation  
**Primary Outcome:** Undiagnosed hypertension (mean systolic BP ≥ 130 mmHg or diastolic BP ≥ 80 mmHg among participants without a prior diagnosis or antihypertensive treatment)  
**Secondary Outcome (Sensitivity Analysis):** Stage 2 hypertension (≥ 140/90 mmHg)

---

## 1. Executive Summary

This study evaluates whether progressively adding **24-hour dietary recall** (Tier 2) and **clinical anthropometrics + routine blood biomarkers** (Tier 3) improves screening discrimination for undiagnosed hypertension over **demographics and socioeconomic factors alone** (Tier 1).

Across **8,299 U.S. adults** (training cycle 2017–2020: $n = 4,671$; held-out temporal test cycle 2021–2023: $n = 3,628$):
* **Tier 3 substantially outperformed Tiers 1 and 2:** Adding anthropometrics and routine lab biomarkers to demographics and diet increased test-set ROC-AUC by **+0.045** (95% CI: 0.034–0.056) and PR-AUC by **+0.049** (95% CI: 0.030–0.068).
* **Dietary recall alone offered modest gains:** Tier 2 improved over Tier 1 by **+0.005 ROC-AUC** (95% CI: 0.002–0.009) and **+0.010 PR-AUC** (95% CI: 0.004–0.017).
* **Linear vs. non-linear models performed comparably:** `LR-T3` achieved a test ROC-AUC of **0.696** (95% CI: 0.678–0.714), statistically indistinguishable from tuned `XGB-T3` at **0.691** (95% CI: 0.673–0.709; $\Delta\text{AUC} = -0.005$, 95% CI: $-0.013$ to $0.003$). `XGB-T3` achieved better probability calibration (Brier score **0.196** vs. **0.221**) and higher sensitivity (**74.2%** vs. **70.9%**).
* **Age, liver enzymes (GGT), waist circumference, cholesterol, and renal markers** dominated model explanations in both multivariable odds ratios and SHAP values.

---

## 2. Cohort & Baseline Characteristics (`outputs/tables/table1.csv`)

The analytic cohort comprises **8,299 participants**: **2,683 hypertensive** (32.3%) and **5,616 normotensive** (67.7%), split temporally into **train ($n = 4,671$, 2017–2020)** and **test ($n = 3,628$, 2021–2023)**.

| Feature | Description | Hypertensive (Unweighted, $n=2,683$) | Normotensive (Unweighted, $n=5,616$) | Hypertensive (Weighted) | Normotensive (Weighted) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`RIDAGEYR`** | Age (years) | 52.78 (16.36) | 43.72 (16.53) | 49.87 | 41.51 |
| **`INDFMPIR`** | Poverty Income Ratio | 2.81 (1.63) | 2.82 (1.67) | 3.13 | 3.14 |
| **`DR1TSODI`** | Dietary Sodium (mg) | 3389.81 (1849.22) | 3366.49 (1849.61) | 3466.08 | 3400.95 |
| **`DR1TPOTA`** | Dietary Potassium (mg) | 2547.39 (1329.12) | 2575.87 (1287.07) | 2594.50 | 2594.82 |
| **`DR1TKCAL`** | Energy Intake (kcal) | 2130.00 (1015.61) | 2121.69 (992.95) | 2170.07 | 2134.10 |
| **`DR1TALCO`** | Alcohol Intake (g) | 11.04 (28.64) | 8.28 (23.59) | 12.52 | 8.72 |
| **`BMXBMI`** | BMI ($\text{kg/m}^2$) | 30.03 (7.06) | 28.15 (6.78) | 30.44 | 27.90 |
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

| Comparison | Metric | Difference ($\Delta$) | 95% CI | Statistically Significant? |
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

Performance stratified across age, sex, and race/ethnicity on the held-out test set ($n = 3,628$):

| Dimension | Subgroup | $n$ | $n$ Positive | Sensitivity (95% CI) | Specificity (95% CI) | FNR | PPR |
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

## 9. Comparative Benchmark: XGB-T3 vs. TabPFN-T3 and Ensembles

To evaluate whether a tabular foundation model improves out-of-sample discrimination and calibration over the baseline gradient-boosted tree pipeline (`XGB-T3`), we ran a controlled temporal benchmark using `src/tabpfn_benchmark.py`. All models were trained on the **2017–2020** cycle (`n=4,671`) using the 25 Tier 3 features and evaluated strictly on the held-out **2021–2023** test cycle (`n=3,628`). Classification thresholds were selected strictly via Youden's *J* on 5-fold stratified group out-of-fold (OOF) predictions to avoid test-set leakage.

### 2021–2023 Test Set Results

| Model | Threshold | ROC-AUC | PR-AUC | F1 | Sensitivity | Specificity | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGB-T3** | 0.327 | 0.6942 | 0.4752 | **0.5474** | **0.7428** | 0.5556 | 0.1951 |
| **TabPFN-T3** | 0.337 | **0.7059** | **0.4871** | 0.5399 | 0.6918 | 0.6014 | **0.1926** |
| **Blend (50% XGB + 50% TabPFN)** | 0.344 | 0.7029 | 0.4832 | 0.5418 | 0.6936 | 0.6035 | 0.1931 |
| **Stacking (LR meta-learner)** | 0.336 | 0.7046 | 0.4851 | 0.5354 | 0.6576 | **0.6344** | 0.1937 |

*Full numerical output is saved in `outputs/tables/tabpfn_comparison.csv`.*

### Key Takeaways
* **Probabilistic ranking and calibration:** `TabPFN-T3` achieved the highest **ROC-AUC** (`0.7059`, `+0.0117` over `XGB-T3`), highest **PR-AUC** (`0.4871`, `+0.0119`), and lowest **Brier score** (`0.1926` vs. `0.1951`).
* **Threshold-specific screening trade-off:** At its Youden's *J* threshold (`0.327`), `XGB-T3` retained higher **sensitivity** (`0.7428` vs. `0.6918`) and the top **F1 score** (`0.5474`), catching more undiagnosed hypertension cases at the cost of lower specificity (`0.5556`).
* **Ensembling:** Neither the 50/50 probability blend (`ROC-AUC 0.7029`) nor logistic regression stacking (`0.7046`) outperformed standalone `TabPFN-T3`, indicating largely correlated error profiles across the two model families. Stacking achieved the highest specificity (`0.6344`).
* **Deployment note:** `TabPFN-T3` offers modest discrimination and calibration gains, whereas `XGB-T3` remains easier to deploy locally on CPU without GPU hardware or Prior Labs model-weight licensing.

---

## 10. Limitations & Conclusion

1. **Missing features:** `LBXGLU` (fasting glucose) and `LBXTR` (triglycerides) were absent from the analytic cohort and skipped.
2. **Temporal distribution shift:** Performance declined slightly on the held-out future NHANES cycle, illustrating why temporal validation is essential.
3. **Age-driven operating points:** Global thresholds under-detect younger adults (20–39) and over-flag older adults (60+).

Overall, **routine blood biomarkers and waist circumference add meaningful, statistically significant screening signal (+0.045 ROC-AUC) beyond demographics and diet alone**, and a transparent, regularized logistic regression (`LR-T3`) matches XGBoost in discrimination while remaining directly interpretable.
