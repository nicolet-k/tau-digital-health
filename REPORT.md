# Screening for Undiagnosed Hypertension Using Explainable Machine Learning on NHANES 2017–2023

**Authors:** Nicole Tesla Kreimer, Erna Jiraskova, Pavel Eidelman  
**Course:** Data Science in Healthcare  
**Repository:** `tau-digital-health`

---

## 1. Introduction & Research Question

Hypertension is a leading modifiable risk factor for cardiovascular morbidity and mortality, yet a substantial proportion of adults remain unaware of their elevated blood pressure. While prior machine learning studies on the National Health and Nutrition Examination Survey (NHANES) have largely predicted *overall* hypertension—mixing already-diagnosed and treated patients with undiagnosed individuals—a clinically actionable screening tool must identify **undiagnosed hypertension** among adults who believe they are normotensive.

* **Research Question:** Among U.S. adults with no prior diagnosis of hypertension (`BPQ020 = No`), how accurately can an explainable machine learning model trained on routine demographic, dietary, anthropometric, and metabolic laboratory features identify undiagnosed hypertension ($\ge 130/80$ mmHg), and how well does its performance generalize across time and demographic subgroups?
* **Literature Anchors & Gap Addressed:**
  1. **Data & Modeling Feasibility (`PMC10710553`):** Demonstrated `XGBoost` + `SHAP` modeling of hypertension ($\ge 130/80$ mmHg) on NHANES using nutritional and demographic features, but did not isolate undiagnosed cases, incorporate routine metabolic labs, or evaluate post-2020 survey cycles.
  2. **Clinical Case-Finding & Equity (`Ihenetu et al., JMIR 2026 / PMC13577441`):** Audited a deployed UK NHS machine-learning model for undiagnosed hypertension across ~1.8M patients, finding performance comparable to logistic regression alongside severe age disparities (high sensitivity in older adults but near-zero detection in young adults aged 20–39).
  * **Our Contribution:** We build a leakage-free screening pipeline strictly for **undiagnosed adults**, systematically test whether adding dietary intake and routine laboratory biomarkers improves upon sociodemographics alone, validate out-of-time generalization from pre-pandemic (`2017–2020`) to post-pandemic (`2021–2023`) NHANES cycles, and audit subgroup fairness across age, sex, and race/ethnicity.

---

## 2. Dataset & Analytic Cohort

Data were extracted and merged by participant ID (`SEQN`) across 11 public NHANES modules (`DEMO`, `BPXO`, `BPQ`, `DR1TOT`, `HIQ`, `DIQ`, `BMX`, `BIOPRO`, `GHB`, `HDL`, `TCHOL`) spanning the **2017–March 2020** and **August 2021–August 2023** cycles (`27,493` total participants; `344` merged columns).

### Cohort Selection & Outcome Definition
1. **Adults (`RIDAGEYR >= 20`):** Restricted to adult survey participants.
2. **No Prior Diagnosis (`BPQ020 == 2`):** Restricted to individuals who self-reported never being told by a health professional that they have hypertension.
3. **Valid Clinical Blood Pressure:** Required non-null mean systolic (`MEAN_SYS_BP`) and diastolic (`MEAN_DIA_BP`) readings averaged across up to three oscillometric examination measurements (`BPXOSY1–3`, `BPXODI1–3`).
4. **Final Analytic Cohort:** **$N = 8,299$ adults** — split temporally into **$n = 4,671$** in `2017–2020` (training/CV) and **$n = 3,628$** in `2021–2023` (held-out out-of-time test set).
5. **Ground-Truth Labels:** Primary outcome defined as **undiagnosed hypertension ($\ge 130/80$ mmHg)** (`2,683` cases; `32.3%` overall prevalence), with a secondary sensitivity threshold at **$\ge 140/90$ mmHg** (Stage 2 hypertension) All blood pressure variables (`BPXO*`, `BPQ*`, `MEAN_*`) were strictly excluded from model inputs to prevent target leakage.

### Table 1: Baseline Characteristics of the Analytic Cohort ($N = 8,299$)
*(Unweighted values show mean (SD) or modal category %; survey-weighted values incorporate NHANES examination weights.)*

| Variable | Description | Undiagnosed HTN Unweighted ($n=2,683$) | Normotensive Unweighted ($n=5,616$) | Undiagnosed HTN Weighted | Normotensive Weighted |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `RIDAGEYR` | Age (years) | 52.78 (16.36) | 43.72 (16.53) | 49.87 | 41.51 |
| `RIAGENDR` | Sex (modal category) | Male: 54.8% | Female: 57.0% | Male: 56.0% | Female: 54.8% |
| `RIDRETH3` | Non-Hispanic White (%) | 46.9% | 45.3% | 63.3% | 61.3% |
| `DMDEDUC2` | Education (modal category) | Some college: 30.2% | College grad+: 34.7% | Some college: 29.6% | College grad+: 38.8% |
| `INDFMPIR` | Income-to-poverty ratio | 2.81 (1.63) | 2.82 (1.67) | 3.13 | 3.14 |
| `HIQ011` | Covered by health insurance (%) | 85.0% | 84.4% | 87.0% | 86.9% |
| `BMXBMI` | Body Mass Index ($\text{kg/m}^2$) | 30.03 (7.06) | 28.15 (6.78) | 30.44 | 27.90 |
| `BMXWAIST` | Waist circumference (cm) | 101.85 (16.03) | 95.43 (15.97) | 102.89 | 95.08 |
| `DIQ010` | No prior diabetes diagnosis (%) | 88.4% | 91.8% | 90.9% | 93.7% |
| `DR1TSODI` | Dietary sodium intake (mg/day) | 3389.81 (1849.22) | 3366.49 (1849.61) | 3466.08 | 3400.95 |
| `DR1TPOTA` | Dietary potassium intake (mg/day) | 2547.39 (1329.12) | 2575.87 (1287.07) | 2594.50 | 2594.82 |
| `DR1TKCAL` | Total energy intake (kcal/day) | 2130.00 (1015.61) | 2121.69 (992.95) | 2170.07 | 2134.10 |
| `DR1TCAFF` | Dietary caffeine intake (mg/day) | 153.58 (200.10) | 142.21 (198.12) | 175.88 | 157.02 |
| `DR1TALCO` | Dietary alcohol intake (g/day) | 11.04 (28.64) | 8.28 (23.59) | 12.52 | 8.72 |
| `LBXGH` | Glycohemoglobin / HbA1c (%) | 5.80 (1.09) | 5.54 (0.88) | 5.69 | 5.46 |
| `LBXTC` | Total cholesterol (mg/dL) | 197.01 (42.99) | 186.03 (39.72) | 198.11 | 186.46 |
| `LBDHDD` | HDL cholesterol (mg/dL) | 54.14 (16.32) | 54.80 (14.82) | 53.87 | 54.50 |
| `LBXSATSI` | ALT liver enzyme (U/L) | 25.02 (20.78) | 20.40 (15.35) | 27.19 | 20.63 |
| `LBXSASSI` | AST liver enzyme (U/L) | 23.74 (14.73) | 21.11 (12.70) | 24.36 | 21.16 |
| `LBXSGTSI` | GGT liver enzyme (U/L) | 35.82 (51.26) | 24.91 (47.02) | 35.95 | 24.03 |
| `LBXSCR` | Serum creatinine (mg/dL) | 0.88 (0.26) | 0.83 (0.23) | 0.88 | 0.84 |
| `LBXSBU` | Blood urea nitrogen (mg/dL) | 14.34 (4.56) | 13.86 (4.55) | 14.28 | 13.84 |

---

## 3. Methodology & Pipeline Verification

* **Preprocessing (`src/preprocess.py`):** Numeric features were imputed using training-set medians and scaled (`StandardScaler` for Logistic Regression); categorical features were imputed using most-frequent values and one-hot encoded (`handle_unknown="ignore"`). All transformers were fitted strictly on `2017–2020` training folds to prevent data leakage.
* **Progressive Feature-Tier Ablation & Models (`src/models.py`):**
  * **Tier 1 (`LR-T1`):** Regularized multivariable Logistic Regression on sociodemographics alone.
  * **Tier 2 (`LR-T2`):** Logistic Regression adding 24-hour dietary intake variables (`DR1TOT`).
  * **Tier 3 (`LR-T3`):** Logistic Regression adding anthropometric and routine metabolic laboratory markers (`BMX`, `BIOPRO`, `GHB`, `HDL`, `TCHOL`, `DIQ`).
  * **Gradient Boosting (`XGB-T3`):** `XGBoost` classifier tuned via 5-fold `GroupKFold` cross-validation on `2017–2020` (`random_state = 42`), paired with `SHAP` (`TreeExplainer`) for global and local feature attribution.
* **Automated Testing (`tests/test_pipeline.py`):** Verified via `pytest` (`8/8` passing tests) confirming zero `SEQN` overlap between train and test sets, zero blood pressure columns in `X`, strict cohort inclusion criteria, binary target integrity, and valid physiological bounds.

---

## 4. Results

### 4.1 Feature-Tier Ablation & Temporal Generalization (`2017–2020` CV vs. `2021–2023` Test)

| Model & Feature Tier | Split | ROC-AUC | PR-AUC | F1 | Sensitivity | Specificity | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR-T1** (Sociodemographics) | CV (2017–20) | 0.696 | 0.502 | 0.543 | 0.624 | 0.667 | 0.221 |
| **LR-T1** (Sociodemographics) | **Test (2021–23)** | **0.646** | **0.421** | **0.492** | **0.616** | **0.593** | **0.238** |
| **LR-T2** (+ Dietary intake) | CV (2017–20) | 0.700 | 0.507 | 0.539 | 0.620 | 0.663 | 0.220 |
| **LR-T2** (+ Dietary intake) | **Test (2021–23)** | **0.651** | **0.431** | **0.492** | **0.608** | **0.606** | **0.235** |
| **LR-T3** (+ Clinical & metabolic labs) | CV (2017–20) | 0.728 | 0.526 | 0.573 | 0.679 | 0.660 | 0.211 |
| **LR-T3** (+ Clinical & metabolic labs) | **Test (2021–23)** | **0.696** | **0.480** | **0.530** | **0.654** | **0.628** | **0.221** |
| **XGB-T3** (Full feature set) | CV (2017–20) | 0.727 | 0.522 | 0.590 | 0.787 | 0.564 | 0.191 |
| **XGB-T3** (Full feature set) | **Test (2021–23)** | **0.691** | **0.470** | **0.545** | **0.778** | **0.507** | **0.196** |

1. **Incremental Value of Routine Labs & Anthropometrics:** Adding dietary recall variables (`LR-T2`) yielded only a minor gain over sociodemographics (`+0.005` test ROC-AUC), whereas adding anthropometric and routine metabolic lab features (`LR-T3`) produced a substantial improvement (`+0.050` ROC-AUC, from `0.646` to `0.696`; `+0.059` PR-AUC, from `0.421` to `0.480`).
2. **Logistic Regression vs. XGBoost:** Overall test discrimination was comparable between `LR-T3` (`ROC-AUC = 0.696`) and `XGB-T3` (`ROC-AUC = 0.691`), consistent with Ihenetu et al. (2026). However, `XGB-T3` achieved markedly better probability calibration (`Brier = 0.196` vs. `0.221`) and higher sensitivity (`77.8%` vs. `65.4%`) at a lower specificity (`50.7%`), favoring early screening capture.
3. **Temporal Shift:** Every model experienced a `~0.03–0.05` ROC-AUC decline when evaluated out-of-time on `2021–2023`, demonstrating why temporal validation prevents optimistic performance estimates.

![ROC Curves](outputs/figures/roc_curves.png)
![Precision-Recall Curves](outputs/figures/pr_curves.png)
![Calibration Curves](outputs/figures/calibration_curves.png)

---

### 4.2 Sensitivity Analysis at the $\ge 140/90$ mmHg Threshold (`2021–2023` Test Set)

When tightening the target definition to Stage 2 undiagnosed hypertension ($\ge 140/90$ mmHg), discrimination improved for both full-feature models (`ROC-AUC = 0.732` for `XGB-T3` and `0.730` for `LR-T3`), indicating stronger clinical and metabolic separation in more severe undiagnosed cases:

| Model | ROC-AUC | PR-AUC | F1 | Sensitivity | Specificity | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR-T3** ($\ge 140/90$ mmHg) | 0.730 | 0.238 | 0.299 | 0.682 | 0.655 | 0.206 |
| **XGB-T3** ($\ge 140/90$ mmHg) | 0.732 | 0.241 | 0.291 | 0.809 | 0.552 | 0.090 |

---

### 4.3 Model Explainability (`SHAP`)

Global and local `SHAP` explanations for `XGB-T3` confirm that age, central adiposity (`BMXWAIST`, `BMXBMI`), sex, glycemic status (`LBXGH`), lipids (`LBXTC`), and liver/renal biochemistry markers (`LBXSGTSI`, `LBXSATSI`, `LBXSCR`) are the primary drivers of predicted undiagnosed hypertension risk.

![SHAP Global Feature Importance](outputs/figures/shap_bar.png)
![SHAP Beeswarm Summary](outputs/figures/shap_beeswarm.png)
![SHAP Local Waterfall Explanation](outputs/figures/shap_waterfall_sample0.png)

---

### 4.4 Subgroup Fairness Audit (`XGB-T3` on `2021–2023` Test Set, $n = 3,628$)

| Dimension | Subgroup | $N$ | Positive Cases | Sensitivity (Recall) | False Negative Rate (FNR) | Positive Prediction Rate (PPR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Age Group** | 20–39 | 1,328 | 273 | **38.8%** | **61.2%** | 17.1% |
| **Age Group** | 40–59 | 1,094 | 364 | **79.1%** | **20.9%** | 64.9% |
| **Age Group** | 60+ | 1,206 | 502 | **98.0%** | **2.0%** | 97.5% |
| **Sex** | Female | 2,030 | 553 | **74.0%** | **26.0%** | 50.8% |
| **Sex** | Male | 1,598 | 586 | **81.4%** | **18.6%** | 67.7% |
| **Race/Ethnicity** | Mexican American | 271 | 74 | **67.6%** | **32.4%** | 45.0% |
| **Race/Ethnicity** | Non-Hispanic Asian | 211 | 55 | **74.5%** | **25.5%** | 47.4% |
| **Race/Ethnicity** | Non-Hispanic Black | 348 | 127 | **75.6%** | **24.4%** | 58.6% |
| **Race/Ethnicity** | Other/Multi-Racial | 230 | 73 | **78.1%** | **21.9%** | 56.5% |
| **Race/Ethnicity** | Non-Hispanic White | 2,187 | 711 | **79.2%** | **20.8%** | 62.5% |
| **Race/Ethnicity** | Other Hispanic | 381 | 99 | **79.8%** | **20.2%** | 49.9% |

---

## 5. Discussion, Limitations & AI-Use Statement

### Key Clinical & Equity Takeaways
* **Routine Labs Unlock Screening Signal:** Sociodemographics and 24-hour dietary recalls alone yield modest discrimination (`ROC-AUC ~0.65`), whereas incorporating standard primary-care metabolic labs and anthropometrics lifts test `ROC-AUC` to `~0.70` (`0.73` at $\ge 140/90$ mmHg).
* **Age-Threshold Calibration is Essential:** Replicating the UK NHS audit by Ihenetu et al. (2026), a single global probability cutoff flags `97.5%` of adults aged `60+` (`98.0%` sensitivity) while missing `61.2%` of undiagnosed cases among young adults aged `20–39` (`38.8%` sensitivity). Clinical screening deployments should apply **age-stratified decision thresholds** and monitor sensitivity gaps across sex (`74.0%` female vs. `81.4%` male) and racial/ethnic groups (`67.6%` among Mexican American adults).

### Limitations
* **Cross-Sectional Survey Design:** NHANES captures single-visit blood pressure averages rather than confirmatory ambulatory blood pressure monitoring, and findings represent predictive screening associations rather than causal relationships.
* **Self-Reported Covariates:** Prior diagnosis (`BPQ020`) and single-day 24-hour dietary recalls (`DR1TOT`) are subject to recall and reporting error.

### AI-Use Statement (Transparency, Accountability & Ownership)
In accordance with course guidelines on responsible AI usage:
* **Tools & Workflow:** Kiro (spec-driven development IDE) and LLM assistants (Gemini) were used to formalize `.kiro/specs/` (`requirements.md`, `design.md`, `tasks.md`), generate modular Python scripts in `src/`, scaffold `tests/test_pipeline.py`, and debug local Windows/Anaconda environment issues.
* **Verification & Team Ownership:** All literature references (`PMC10710553`, `PMC13577441`), clinical cohort rules, anti-leakage constraints, `pytest` physiological bounds (including adjusting `LBXGH` lower bound to `2.0%` based on empirical NHANES lab values), and final results were independently executed, inspected, and verified by all team members. Every team member understands the code, methodology, and findings presented in this repository.