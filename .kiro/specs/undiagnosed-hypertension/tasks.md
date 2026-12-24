# Implementation Plan: Screening for Undiagnosed Hypertension (NHANES 2017–2023)

## Overview

This task list translates `requirements.md` and `design.md` into incremental, verifiable engineering steps. Each task maps directly to specific requirements and design components. Tasks are organized into five sequential phases; within each phase, numbered sub-tasks must be completed in order before the next phase begins.

---

## Task Dependency Graph

```json
{
  "waves": [
    { "wave": 1, "tasks": [1] },
    { "wave": 2, "tasks": [2] },
    { "wave": 3, "tasks": [3, 4] },
    { "wave": 4, "tasks": [5] },
    { "wave": 5, "tasks": [6] },
    { "wave": 6, "tasks": [7] },
    { "wave": 7, "tasks": [8] },
    { "wave": 8, "tasks": [9] },
    { "wave": 9, "tasks": [10] }
  ]
}
```

---

## Tasks

### Phase 1: Repository Setup & Configuration

- [x] 1. Initialize project structure and configuration files
  - [x] 1.1 Create directory structure: `config/`, `src/`, `tests/`, `outputs/tables/`, `outputs/figures/`, and local-only `data/raw/`, `data/processed/`.
  - [x] 1.2 Verify `.gitignore` excludes `data/`, `*.xpt`, `*.XPT`, `*.csv`, `.env`, and `__pycache__/`.
  - [x] 1.3 Create `requirements.txt` with pinned dependencies (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `statsmodels`, `matplotlib`, `seaborn`, `pyyaml`, `pytest`).
  - [x] 1.4 Create `config/features.yaml` defining `feature_tiers` (Tier 1: sociodemographics; Tier 2: + dietary intake; Tier 3: + routine metabolic lab biomarkers), `forbidden_prefixes` (`BPXO`, `BPQ`, `MEAN_SYS`, `MEAN_DIA`, `target_`), `missingness_threshold`, and `random_state: 42`.
  - *Maps to: Req 3.1–3.3, Req 11.1, Req 11.3*

---

### Phase 2: Data Acquisition, Cohort Construction & EDA

- [x] 2. Implement NHANES data loading and merging (`src/data_load.py`)
  - [x] 2.1 Implement download and caching of the 11 `.XPT` modules (`DEMO`, `BPXO`, `BPQ`, `DR1TOT`, `HIQ`, `DIQ`, `BMX`, `BIOPRO`, `GHB`, `HDL`, `TCHOL`) for both `2017–2020` (`P_*`) and `2021–2023` (`*_L`) into `data/raw/`.
  - [x] 2.2 Left-join modules per cycle on `SEQN`, drop duplicate non-key columns, tag `SURVEY_CYCLE`, and log total merged participant and variable counts (`27,493 × 344`).
  - [x] 2.3 Flag and log any candidate features collected in only one of the two cycles.
  - *Maps to: Req 1.1, Req 4.4, Req 11.1*

- [x] 3. Implement cohort filtering and outcome labeling (`src/cohort.py`)
  - [x] 3.1 Compute `MEAN_SYS_BP` and `MEAN_DIA_BP` across available `BPXO` readings.
  - [x] 3.2 Apply sequential inclusion/exclusion filters (`RIDAGEYR >= 20`, `BPQ020 == 2` ["No"], valid non-null `MEAN_SYS_BP` & `MEAN_DIA_BP`) and log exact participant counts at each step.
  - [x] 3.3 Verify final cohort counts (`n = 8,299`: `4,671` in `2017–2020` and `3,628` in `2021–2023`) and log explanations for any discrepancy.
  - [x] 3.4 Generate binary targets `target_130_80` (primary, expected prevalence `32.3%`) and `target_140_90` (sensitivity analysis).
  - *Maps to: Req 1.2–1.4, Req 2.1–2.4*

- [x] 4. Implement descriptive analysis and missingness reporting (`src/eda.py`)
  - [x] 4.1 Generate `outputs/tables/missingness_summary.csv` reporting missingness percentages overall and per `SURVEY_CYCLE`, flagging features exceeding the agreed threshold.
  - [x] 4.2 Finalize team *Open Decisions* in `config/features.yaml` (missingness cutoff/strategy, survey weight variable, cycle-specific feature handling, decision threshold rule, and diabetes/HbA1c leakage check).
  - [x] 4.3 Generate `outputs/tables/table1.csv` comparing undiagnosed hypertensive (`1`) vs. normotensive (`0`) adults across demographic, socioeconomic, dietary, and metabolic variables, reporting both unweighted and survey-weighted prevalence estimates (`WTMECPRP` / `WTMEC2YR`).
  - *Maps to: Req 4.1, Req 4.3–4.4, Req 5.1–5.3*

---

### Phase 3: Anti-Leakage Preprocessing & Baseline Modeling

- [x] 5. Build leakage-free preprocessing pipeline (`src/preprocess.py`)
  - [x] 5.1 Implement explicit temporal split separating `2017–2020` (Train) from `2021–2023` (Held-out Test).
  - [x] 5.2 Enforce programmatic feature filtering against `config/features.yaml`, asserting zero columns match `forbidden_prefixes` or post-diagnosis treatment proxies at every tier.
  - [x] 5.3 Build `sklearn.compose.ColumnTransformer` for numeric imputation/scaling and categorical imputation/one-hot encoding, ensuring `.fit()` is executed **exclusively** on the `2017–2020` training set.
  - *Maps to: Req 3.2–3.4, Req 4.2, Req 8.1–8.2*

- [x] 6. Train and evaluate Logistic Regression baselines across all three feature tiers (`src/models.py`)
  - [x] 6.1 Fit Regularized Logistic Regression **Tier 1** (sociodemographics only: `RIDAGEYR`, `RIAGENDR`, `RIDRETH3`, `DMDEDUC2`, `INDFMPIR`, `HIQ011`) using `2017–2020` training data.
  - [x] 6.2 Fit Regularized Logistic Regression **Tier 2** (Tier 1 + dietary intake features: sodium, potassium, sodium-to-potassium ratio, calories, caffeine, alcohol) using `2017–2020` training data.
  - [x] 6.3 Fit Regularized Logistic Regression **Tier 3** (Tier 2 + routine metabolic lab biomarkers: BMI, waist circumference, diabetes status, HbA1c, glucose, triglycerides, HDL, total cholesterol, liver/kidney markers) using `2017–2020` training data.
  - [x] 6.4 Export Odds Ratios (OR) with 95% confidence intervals for Tier 3 to `outputs/tables/logistic_regression_ors.csv` and record CV and test ROC-AUC / PR-AUC for all three tiers.
  - *Maps to: Req 6.1–6.3, Req 8.3*

---

### Phase 4: Machine Learning Modeling, Explainability & Evaluation

- [x] 7. Train and tune XGBoost classifier (`src/models.py`)
  - [x] 7.1 Configure `XGBClassifier` (`random_state=42`) on the same Tier 3 training data and feature matrix as LR Tier 3.
  - [x] 7.2 Tune hyperparameters using 5-fold `GroupKFold` cross-validation grouped by `SEQN` strictly within `2017–2020`.
  - [x] 7.3 Select and document the binary classification decision threshold using `2017–2020` out-of-fold predictions only.
  - *Maps to: Req 7.1–7.2, Req 8.2, Req 9.2, Req 11.3*

- [x] 8. Run out-of-time evaluation, feature-tier comparison, SHAP explainability, and fairness audit (`src/evaluate.py`)
  - [x] 8.1 Evaluate all four models (LR-T1, LR-T2, LR-T3, XGB-T3) side-by-side on `2017–2020` (CV) and `2021–2023` (Test), saving ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, and Brier scores to `outputs/tables/feature_tier_comparison.csv`. This structured comparison directly tests whether adding dietary and metabolic lab features improves discrimination over sociodemographics alone, and whether `XGBoost` adds value over the LR baseline at Tier 3.
  - [x] 8.2 Generate ROC curves, Precision-Recall curves, and Calibration plots for all four models in `outputs/figures/`.
  - [x] 8.3 Compute `SHAP` values (`shap.TreeExplainer`) on the final `XGBoost` model. Export global feature importance plots (beeswarm + bar) with features grouped by tier (sociodemographic, dietary, metabolic lab) to `outputs/figures/`. Export at least one individual-level waterfall explanation.
  - [x] 8.4 Run the subgroup fairness audit on `2021–2023` reporting **Sensitivity (Recall)**, **False Negative Rate (FNR)**, and **Positive Prediction Rate (PPR)** for each subgroup — age group (20–39, 40–59, 60+), sex, and race/ethnicity. Flag any subgroup with `n < 50` or fewer than 10 positive cases as unstable. Pay particular attention to FNR differences between younger (20–39) and older (60+) adults. Save results to `outputs/tables/subgroup_fairness.csv`.
  - [x] 8.5 Re-run LR Tier 3 and `XGBoost` for the sensitivity outcome `target_140_90` and save comparison metrics to `outputs/tables/sensitivity_140_90.csv`.
  - *Maps to: Req 2.4, Req 7.3–7.4, Req 8.3, Req 9.1–9.4*

---

### Phase 5: Automated Testing & Final Deliverables

- [x] 9. Implement and run automated `pytest` verification suite (`tests/test_pipeline.py`)
  - [x] 9.1 Write `test_no_seqn_overlap` to confirm zero participant overlap between `2017–2020` and `2021–2023`.
  - [x] 9.2 Write `test_no_bp_leakage` to verify zero blood pressure or target-derived features exist in `X` at every tier.
  - [x] 9.3 Write `test_cohort_criteria_and_counts` and `test_binary_target_integrity` to verify inclusion rules, exact cohort sizes, and `{0, 1}` target values.
  - [x] 9.4 Write `test_plausible_ranges` and `test_missing_data_handling` to validate physiological feature bounds and absence of unexpected `NaN`/`inf` values post-preprocessing.
  - [x] 9.5 Write `test_feature_tier_ablation` to assert Tier 1 ⊂ Tier 2 ⊂ Tier 3 column sets and that each tier's feature matrix contains exactly the columns declared in `config/features.yaml`.
  - [x] 9.6 Write `test_fairness_metrics_complete` to assert that `outputs/tables/subgroup_fairness.csv` contains Sensitivity, FNR, and PPR for every age group (20–39, 40–59, 60+), sex, and race/ethnicity subgroup, with no missing metric values for stable subgroups (`n >= 50`).
  - [x] 9.7 Execute `pytest -v` and confirm 100% pass rate before freezing final tables and figures.
  - *Maps to: Req 10.1–10.2*

- [x] 10. Reproducibility check and final submission package
  - [x] 10.1 Update `README.md` with exact commands to download data, run the end-to-end pipeline, and execute `pytest`.
  - [x] 10.2 Verify end-to-end clean run from scratch with fixed seeds and confirm no raw data files are tracked by Git.
  - [x] 10.3 Prepare final report, presentation slides, and AI-usage disclosure statement for submission.
  - *Maps to: Req 11.1–11.4*

---

## Notes

- All open design decisions (missingness strategy, survey weight variable, decision threshold rule, diabetes/HbA1c leakage check, cycle-specific feature handling) must be resolved in `config/features.yaml` before Phase 3 begins (Task 4.2).
- Raw NHANES `.XPT` files must never be committed to Git; `data/` is in `.gitignore`.
- Random seed `42` is fixed in `config/features.yaml` and must be passed explicitly to all model constructors and CV splitters.
- The `pytest` suite (Task 9) is a hard gate: no final metrics or figures may be reported until all tests pass.
