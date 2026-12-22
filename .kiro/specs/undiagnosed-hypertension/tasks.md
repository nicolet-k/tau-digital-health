# Implementation Plan: Screening for Undiagnosed Hypertension (NHANES 2017–2023)

This task list translates `requirements.md` and `design.md` into incremental, verifiable engineering steps. Each task maps directly to specific requirements and design components.

---

## Phase 1: Repository Setup & Configuration

- [ ] **1. Initialize project structure and configuration files**
  - [ ] 1.1 Create directory structure: `config/`, `src/`, `tests/`, `outputs/tables/`, `outputs/figures/`, and local-only `data/raw/`, `data/processed/`.
  - [ ] 1.2 Verify `.gitignore` excludes `data/`, `*.xpt`, `*.XPT`, `*.csv`, `.env`, and `__pycache__/`.
  - [ ] 1.3 Create `requirements.txt` with pinned dependencies (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `shap`, `statsmodels`, `matplotlib`, `seaborn`, `pyyaml`, `pytest`).
  - [ ] 1.4 Create `config/features.yaml` defining `candidate_features` (grouped by demographics, socioeconomic, dietary, anthropometric/lab), `forbidden_prefixes` (`BPXO`, `BPQ`, `MEAN_SYS`, `MEAN_DIA`, `target_`), `missingness_threshold`, and `random_state: 42`.
  - *Maps to: Req 3.1–3.3, Req 11.1, Req 11.3*

---

## Phase 2: Data Acquisition, Cohort Construction & EDA

- [ ] **2. Implement NHANES data loading and merging (`src/data_load.py`)**
  - [ ] 2.1 Implement download and caching of the 11 `.XPT` modules (`DEMO`, `BPXO`, `BPQ`, `DR1TOT`, `HIQ`, `DIQ`, `BMX`, `BIOPRO`, `GHB`, `HDL`, `TCHOL`) for both `2017–2020` (`P_*`) and `2021–2023` (`*_L`) into `data/raw/`.
  - [ ] 2.2 Left-join modules per cycle on `SEQN`, drop duplicate non-key columns, tag `SURVEY_CYCLE`, and log total merged participant and variable counts (`27,493 × 344`).
  - [ ] 2.3 Flag and log any candidate features collected in only one of the two cycles.
  - *Maps to: Req 1.1, Req 4.4, Req 11.1*

- [ ] **3. Implement cohort filtering and outcome labeling (`src/cohort.py`)**
  - [ ] 3.1 Compute `MEAN_SYS_BP` and `MEAN_DIA_BP` across available `BPXO` readings.
  - [ ] 3.2 Apply sequential inclusion/exclusion filters (`RIDAGEYR >= 20`, `BPQ020 == 2` ["No"], valid non-null `MEAN_SYS_BP` & `MEAN_DIA_BP`) and log exact participant counts at each step.
  - [ ] 3.3 Verify final cohort counts (`n = 8,299`: `4,671` in `2017–2020` and `3,628` in `2021–2023`) and log explanations for any discrepancy.
  - [ ] 3.4 Generate binary targets `target_130_80` (primary, expected prevalence `32.3%`) and `target_140_90` (sensitivity analysis).
  - *Maps to: Req 1.2–1.4, Req 2.1–2.4*

- [ ] **4. Implement descriptive analysis and missingness reporting (`src/eda.py`)**
  - [ ] 4.1 Generate `outputs/tables/missingness_summary.csv` reporting missingness percentages overall and per `SURVEY_CYCLE`, flagging features exceeding the agreed threshold.
  - [ ] 4.2 Finalize team *Open Decisions* in `config/features.yaml` (missingness cutoff/strategy, survey weight variable, cycle-specific feature handling, decision threshold rule, and diabetes/HbA1c leakage check).
  - [ ] 4.3 Generate `outputs/tables/table1.csv` comparing undiagnosed hypertensive (`1`) vs. normotensive (`0`) adults across demographic, socioeconomic, dietary, and metabolic variables, reporting both unweighted and survey-weighted prevalence estimates (`WTMECPRP` / `WTMEC2YR`).
  - *Maps to: Req 4.1, Req 4.3–4.4, Req 5.1–5.3*

---

## Phase 3: Anti-Leakage Preprocessing & Baseline Modeling

- [ ] **5. Build leakage-free preprocessing pipeline (`src/preprocess.py`)**
  - [ ] 5.1 Implement explicit temporal split separating `2017–2020` (Train) from `2021–2023` (Held-out Test).
  - [ ] 5.2 Enforce programmatic feature filtering against `config/features.yaml`, asserting zero columns match `forbidden_prefixes` or post-diagnosis treatment proxies.
  - [ ] 5.3 Build `sklearn.compose.ColumnTransformer` for numeric imputation/scaling and categorical imputation/one-hot encoding, ensuring `.fit()` is executed **exclusively** on the `2017–2020` training set.
  - *Maps to: Req 3.2–3.4, Req 4.2, Req 8.1–8.2*

- [ ] **6. Train and evaluate Logistic Regression baselines (`src/models.py`)**
  - [ ] 6.1 Fit Regularized Multivariable Logistic Regression on **demographics only** (Model 1A) using `2017–2020` training data.
  - [ ] 6.2 Fit Regularized Multivariable Logistic Regression on the **full feature set** (Model 1B) using `2017–2020` training data.
  - [ ] 6.3 Export Odds Ratios (OR) with 95% confidence intervals (`outputs/tables/logistic_regression_ors.csv`) and record benchmark CV and test ROC-AUC / PR-AUC.
  - *Maps to: Req 6.1–6.3, Req 8.3*

---

## Phase 4: Machine Learning Modeling, Explainability & Evaluation

- [ ] **7. Train and tune XGBoost classifier (`src/models.py`)**
  - [ ] 7.1 Configure `XGBClassifier` (`random_state=42`) on the exact same training data and feature matrix as Model 1B.
  - [ ] 7.2 Tune hyperparameters using 5-fold `GroupKFold` cross-validation grouped by `SEQN` strictly within `2017–2020`.
  - [ ] 7.3 Select and document the binary classification decision threshold using `2017–2020` out-of-fold predictions only.
  - *Maps to: Req 7.1–7.2, Req 8.2, Req 9.2, Req 11.3*

- [ ] **8. Run out-of-time evaluation, SHAP explainability, and fairness audit (`src/evaluate.py`)**
  - [ ] 8.1 Evaluate Logistic Regression and `XGBoost` side-by-side on `2017–2020` (CV) and `2021–2023` (Test), saving ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, and Brier scores to `outputs/tables/model_comparison.csv`.
  - [ ] 8.2 Generate ROC curves, Precision-Recall curves, and Calibration plots in `outputs/figures/`.
  - [ ] 8.3 Compute `SHAP` values (`shap.TreeExplainer`) on the final `XGBoost` model and export global feature importance plots (beeswarm + bar) and at least one individual waterfall explanation to `outputs/figures/`.
  - [ ] 8.4 Run subgroup fairness audit on `2021–2023` stratified by age group, sex, and race/ethnicity, flagging any subgroup with small sample size (`n < 50`) and saving to `outputs/tables/subgroup_fairness.csv`.
  - [ ] 8.5 Re-run the baseline and `XGBoost` pipeline for the sensitivity outcome `target_140_90` and save comparison metrics to `outputs/tables/sensitivity_140_90.csv`.
  - *Maps to: Req 2.4, Req 7.3–7.4, Req 8.3, Req 9.1–9.4*

---

## Phase 5: Automated Testing & Final Deliverables

- [ ] **9. Implement and run automated `pytest` verification suite (`tests/test_pipeline.py`)**
  - [ ] 9.1 Write `test_no_seqn_overlap` to confirm zero participant overlap between `2017–2020` and `2021–2023`.
  - [ ] 9.2 Write `test_no_bp_leakage` to verify zero blood pressure or target-derived features exist in `X`.
  - [ ] 9.3 Write `test_cohort_criteria_and_counts` and `test_binary_target_integrity` to verify inclusion rules, exact cohort sizes, and `{0, 1}` target values.
  - [ ] 9.4 Write `test_plausible_ranges` and `test_missing_data_handling` to validate physiological feature bounds and absence of unexpected `NaN`/`inf` values post-preprocessing.
  - [ ] 9.5 Execute `pytest -v` and confirm 100% pass rate before freezing final tables and figures.
  - *Maps to: Req 10.1–10.2*

- [ ] **10. Reproducibility check and final submission package**
  - [ ] 10.1 Update `README.md` with exact commands to download data, run the end-to-end pipeline, and execute `pytest`.
  - [ ] 10.2 Verify end-to-end clean run from scratch with fixed seeds and confirm no raw data files are tracked by Git.
  - [ ] 10.3 Prepare final report, presentation slides, and AI-usage disclosure statement for submission.
  - *Maps to: Req 11.1–11.4*