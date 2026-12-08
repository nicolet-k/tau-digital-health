# Design Document: Screening for Undiagnosed Hypertension (NHANES 2017–2023)

## 1. Overview & Data Flow

This document translates the project requirements into a modular, reproducible Python pipeline running on standard CPU hardware. The pipeline processes raw NHANES `.XPT` files locally, enforces strict anti-leakage boundaries between the training cycle (`2017–2020`) and the held-out test cycle (`2021–2023`), trains an interpretable baseline alongside an explainable gradient boosting model, and verifies all assumptions via automated `pytest` tests.

### End-to-End Pipeline Flow
1. **Data Acquisition & Merging (`src/data_load.py`):** Download 11 NHANES `.XPT` modules for both cycles (`P_*` and `*_L`) into local `data/raw/`, left-join on `SEQN` per cycle, and tag `SURVEY_CYCLE`.
2. **Cohort & Outcome Builder (`src/cohort.py`):** Filter to adults aged `>= 20`, `BPQ020 == "No"`, and valid `BPXO` readings; compute primary (`>= 130/80 mmHg`) and sensitivity (`>= 140/90 mmHg`) targets; log inclusion/exclusion flow (expected `n = 8,299`).
3. **Temporal Split:** Separate into Training Cycle `2017–2020` (`n = 4,671`) and Held-Out Test Cycle `2021–2023` (`n = 3,628`).
4. **Preprocessing (`src/preprocess.py`):** Load allowed features from `config/features.yaml`, strictly drop all `BPXO*` / `BPQ*` / BP-derived columns, fit imputers/encoders/scalers on **training data only**, and transform the test set without refitting.
5. **Modeling (`src/models.py`):** Train Regularized Logistic Regression baselines (demographics-only and full feature set) and `XGBoost` (tuned with 5-fold `GroupKFold` CV by `SEQN` on training cycle only). Select decision threshold on training data only.
6. **Out-of-Time Evaluation (`src/evaluate.py`):** Evaluate on `2021–2023` using ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, Calibration plots, `SHAP` global + individual explanations, and Subgroup Fairness Audit (age, sex, race/ethnicity).

---

## 2. Repository Structure

- `.gitignore` — Excludes `data/`, `*.xpt`, `*.csv`, `.env`, and temporary caches
- `README.md` — Project overview and instructions to reproduce
- `requirements.txt` — Pinned Python dependencies
- `.kiro/specs/undiagnosed-hypertension/`
  - `requirements.md` — Functional & non-functional requirements
  - `design.md` — This technical design document
  - `tasks.md` — Step-by-step implementation checklist
- `config/`
  - `features.yaml` — Single source of truth for allowed features & exclusions
- `data/` *(LOCAL ONLY — ignored by Git)*
  - `raw/` — Downloaded NHANES `.XPT` files
  - `processed/` — Merged cohort & train/test files
- `src/`
  - `data_load.py` — Download & merge 11 NHANES modules by `SEQN`
  - `cohort.py` — Cohort filtering, flow logging, primary & sensitivity labels
  - `eda.py` — Missingness report & Table 1 (unweighted + survey-weighted)
  - `preprocess.py` — Anti-leakage feature selection & `sklearn` preprocessing
  - `models.py` — Logistic Regression baseline & `XGBoost` training/CV
  - `evaluate.py` — Metrics, calibration, `SHAP`, and subgroup fairness audit
- `tests/`
  - `test_pipeline.py` — Automated `pytest` suite (leakage, ranges, counts)
- `outputs/` *(Version-controlled summary artifacts — NO raw data)*
  - `tables/` — Table 1, missingness summary, metric comparison CSVs
  - `figures/` — ROC/PR curves, calibration plots, `SHAP` & fairness plots

---

## 3. Component Design (Mapped to Requirements)

### 3.1 Data Acquisition & Merging (`src/data_load.py`) — *Req 1, Req 11*
- **Inputs:** CDC public URLs for NHANES `2017–March 2020` (`P_*.xpt`) and `August 2021–August 2023` (`*_L.xpt`).
- **Modules (11 per cycle):** `DEMO`, `BPXO`, `BPQ`, `DR1TOT`, `HIQ`, `DIQ`, `BMX`, `BIOPRO`, `GHB`, `HDL`, `TCHOL`.
- **Behavior:**
  - Downloads `.XPT` files into `data/raw/` if not already cached locally.
  - Reads files via `pandas.read_sas(..., format="xport")`.
  - Merges all modules within each cycle via a left join anchored on `DEMO` using `SEQN`, dropping duplicate non-key columns.
  - Appends a `SURVEY_CYCLE` column (`"2017-2020"` or `"2021-2023"`) and logs participant and variable counts after merging.

### 3.2 Cohort Construction & Outcome Labeling (`src/cohort.py`) — *Req 1, Req 2*
- **Blood Pressure Computation:** Computes `MEAN_SYS_BP` (row-wise mean of available `BPXOSY1`–`BPXOSY3`) and `MEAN_DIA_BP` (row-wise mean of available `BPXODI1`–`BPXODI3`).
- **Sequential Filtering & Flow Logging:** Logs exact participant counts at every step:
  1. Total merged participants across both cycles.
  2. Adults aged `RIDAGEYR >= 20`.
  3. Self-reported no prior hypertension diagnosis (`BPQ020 == 2`, "No").
  4. Non-null `MEAN_SYS_BP` and `MEAN_DIA_BP`.
- **Verification:** Checks final cohort size against expected `n = 8,299` (`4,671` in `2017–2020`, `3,628` in `2021–2023`) and logs an explicit explanation if counts differ.
- **Outcome Columns:**
  - `target_130_80` (Primary): `1` if `MEAN_SYS_BP >= 130` or `MEAN_DIA_BP >= 80`, else `0` (expected prevalence: `2,683 / 8,299 = 32.3%`).
  - `target_140_90` (Sensitivity): `1` if `MEAN_SYS_BP >= 140` or `MEAN_DIA_BP >= 90`, else `0`.

### 3.3 Feature Configuration & Leakage Prevention (`config/features.yaml`, `src/preprocess.py`) — *Req 3, Req 4*
- **Single Source of Truth (`config/features.yaml`):** Explicitly lists:
  - `candidate_features`: grouped into demographics, socioeconomic/access, dietary intake (including derived `sodium_to_potassium_ratio`), and clinical/anthropometric/laboratory markers.
  - `forbidden_prefixes`: `["BPXO", "BPQ", "MEAN_SYS", "MEAN_DIA", "target_"]` — enforced programmatically so no BP-related or post-diagnosis treatment variable can enter `X`.
  - `missingness_threshold`: configurable maximum allowed missingness (to be finalized in *Open Decisions*).
- **Preprocessing (`sklearn.compose.ColumnTransformer`):**
  - Numeric pipeline: imputation (strategy per *Open Decisions*, e.g., median) + standard scaling (for Logistic Regression).
  - Categorical pipeline: most-frequent / missing-category imputation + one-hot encoding (`handle_unknown="ignore"`).
  - **Strict Fit Boundary:** `.fit()` is called exclusively on the `2017–2020` training data (and inside each CV fold); the `2021–2023` test set only calls `.transform()`.
  - Features absent in one of the two cycles are flagged during data loading and handled explicitly per *Open Decisions*.

### 3.4 Descriptive Analysis & Missingness Reporting (`src/eda.py`) — *Req 4, Req 5*
- **Missingness Report:** Computes percentage of missing values per feature overall and stratified by `SURVEY_CYCLE`, flagging features above the agreed threshold and saving to `outputs/tables/missingness_summary.csv`.
- **Table 1:** Compares undiagnosed hypertensive (`1`) vs. normotensive (`0`) adults across demographic, socioeconomic, dietary, and metabolic variables.
- **Survey Weights:** Reports both unweighted and survey-weighted prevalence estimates, explicitly documenting the NHANES weight variable used (e.g., `WTMECPRP` for 2017–2020 and `WTMEC2YR` for 2021–2023, or combined cycle weights per CDC guidance). Saves Table 1 to `outputs/tables/table1.csv` (no participant-level data).

### 3.5 Modeling & Temporal Validation (`src/models.py`) — *Req 6, Req 7, Req 8*
- **Temporal Split:**
  - Training set: `SURVEY_CYCLE == "2017-2020"` (`n = 4,671`).
  - Held-out test set: `SURVEY_CYCLE == "2021-2023"` (`n = 3,628`).
- **Baseline Model (Logistic Regression):**
  - Model 1A: Regularized multivariable Logistic Regression using **demographics only**.
  - Model 1B: Regularized multivariable Logistic Regression using the **full feature set**.
  - Reports odds ratios (OR) with 95% confidence intervals alongside benchmark ROC-AUC and PR-AUC.
- **Machine Learning Model (`XGBoost`):**
  - Trained on the exact same training data and feature set as Model 1B.
  - Hyperparameter tuning via `GroupKFold` cross-validation (5 folds, grouped by `SEQN`) strictly inside `2017–2020`.
  - Fixed `random_state = 42` across all splits and models.
- **Sensitivity Analysis:** Re-runs the full baseline + `XGBoost` pipeline using `target_140_90` and logs side-by-side results.

### 3.6 Evaluation, Explainability & Fairness (`src/evaluate.py`) — *Req 7, Req 8, Req 9*
- **Decision Threshold Selection:** Chosen strictly on out-of-fold predictions from the `2017–2020` training cycle (rule documented per *Open Decisions*, e.g., Youden's J or fixed sensitivity target), then applied unchanged to `2021–2023`.
- **Metrics Reported (Train CV vs. Test Cycle side-by-side):**
  - ROC-AUC, PR-AUC, F1-score, Sensitivity, Specificity, and Calibration curves (reliability diagram + Brier score).
- **Explainability (`SHAP`):**
  - Computes `shap.TreeExplainer` values for the final `XGBoost` model.
  - Exports global feature importance (beeswarm + bar plot) and at least one individual-level waterfall explanation to `outputs/figures/`.
- **Subgroup Fairness Audit:**
  - Evaluates Sensitivity, Specificity, and ROC-AUC on `2021–2023` stratified by **age group** (e.g., 20–39, 40–59, 60+), **sex**, and **race/ethnicity**.
  - Flags any subgroup with `n < 50` (or fewer than 10 positive cases) as unstable and reports exact subgroup sample sizes.

---

## 4. Testing Strategy (`tests/test_pipeline.py`) — *Req 10*

Automated `pytest` suite that must pass before any final metrics or figures are reported:

| Test Case | Requirement Verified | Assertion |
| :--- | :--- | :--- |
| `test_no_seqn_overlap` | Req 8, Req 10 | `set(train["SEQN"]).isdisjoint(set(test["SEQN"]))` |
| `test_no_bp_leakage` | Req 3, Req 10 | Zero columns in `X` match `BPXO*`, `BPQ*`, `MEAN_SYS*`, `MEAN_DIA*`, or `target_*` |
| `test_cohort_criteria_and_counts` | Req 1, Req 10 | All rows satisfy `RIDAGEYR >= 20`, `BPQ020 == 2`, non-null BP; counts match documented cohort |
| `test_plausible_ranges` | Req 10 | Age in `[20, 120]`, BMI in `[10, 100]`, Systolic BP in `[60, 260]`, Diastolic BP in `[30, 160]`, HbA1c in `[3, 20]` |
| `test_missing_data_handling` | Req 4, Req 10 | Preprocessed matrices contain no `NaN` or `inf` values (for models requiring complete input) |
| `test_binary_target_integrity` | Req 2 | Target values are strictly `{0, 1}` with zero missing values |

---

## 5. Open Design Decisions (Linked to `requirements.md`)

These parameters are isolated in `config/features.yaml` so the team can finalize them without rewriting pipeline code:
1. **Missingness Strategy & Cutoff:** Default planned — median/mode imputation (fitted on train only) + exclude features with `> 30%` missingness (to confirm with team).
2. **Survey Weights:** Default planned — use NHANES examination weights (`WTMECPRP` / `WTMEC2YR`) for descriptive Table 1 prevalence; confirm whether unweighted or weighted training is preferred for `XGBoost`.
3. **Cycle-Specific Features:** Default planned — drop features collected in only one cycle to preserve strict temporal comparability.
4. **Decision Threshold Rule:** Default planned — maximize Youden's J (`Sensitivity + Specificity - 1`) on `2017–2020` CV out-of-fold predictions (or fix Sensitivity at `0.80` for screening).
5. **Diabetes / HbA1c Leakage Check:** Verify during EDA whether self-reported diabetes treatment introduces proxy leakage or remains a legitimate routine clinical predictor.
