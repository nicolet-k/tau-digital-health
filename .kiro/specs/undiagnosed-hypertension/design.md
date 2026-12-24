# Design Document: Screening for Undiagnosed Hypertension (NHANES 2017–2023)

## Overview

This pipeline runs entirely on standard CPU hardware, processes raw NHANES `.XPT` files locally, and enforces a strict temporal boundary between the training cycle (`2017–2020`) and the held-out test cycle (`2021–2023`). It is organized into five independent Python modules under `src/`, a single configuration source of truth under `config/`, and an automated `pytest` suite under `tests/`.

Modeling follows a **three-tier feature ablation** design motivated by the background literature: Tier 1 uses sociodemographics only, Tier 2 adds dietary intake features, and Tier 3 adds routine metabolic laboratory biomarkers. Each tier is evaluated with both a regularized Logistic Regression baseline and `XGBoost`, enabling a direct comparison of whether richer feature sets improve discrimination over sociodemographics alone, and whether gradient boosting adds value over the interpretable baseline at each tier.

---

## Architecture

### Repository Structure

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
  - `models.py` — Logistic Regression (3 tiers) & `XGBoost` training/CV
  - `evaluate.py` — Metrics, calibration, `SHAP`, feature-tier comparison, and subgroup fairness audit
- `tests/`
  - `test_pipeline.py` — Automated `pytest` suite (leakage, ranges, counts, tier integrity, fairness completeness)
- `outputs/` *(Version-controlled summary artifacts — NO raw data)*
  - `tables/` — Table 1, missingness summary, metric comparison CSVs
  - `figures/` — ROC/PR curves, calibration plots, `SHAP` & fairness plots

### Data Flow

```mermaid
flowchart TD
    A["CDC Public URLs\n(P_*.xpt, *_L.xpt)"] --> B["data_load.py\nDownload & merge 11 modules per cycle\nLeft-join on SEQN, tag SURVEY_CYCLE"]
    B --> C["cohort.py\nFilter age ≥ 20, BPQ020=No, valid BP\nCompute MEAN_SYS_BP, MEAN_DIA_BP\nLabel target_130_80 & target_140_90"]
    C --> D["eda.py\nMissingness report + Table 1\nSurvey-weighted prevalence"]
    C --> E["Temporal Split\n2017–2020 Train n=4,671\n2021–2023 Test n=3,628"]
    E --> F["preprocess.py\nColumnTransformer fit on TRAIN ONLY\nEnforce forbidden_prefixes from features.yaml"]
    F --> G["models.py\nLR Tier 1 (sociodemographics)\nLR Tier 2 (+ dietary)\nLR Tier 3 (+ metabolic labs)\nXGBoost Tier 3 (5-fold GroupKFold CV on train)"]
    G --> H["evaluate.py\nOut-of-time test on 2021–2023\nROC-AUC, PR-AUC, F1, Sensitivity, Specificity\nCalibration, SHAP, Feature-Tier Comparison\nSubgroup Fairness Audit (Sensitivity, FNR, PPR)"]
    H --> I["outputs/tables/ & outputs/figures/"]
    F --> J["tests/test_pipeline.py\nLeakage, counts, ranges, tier integrity\nfairness metrics completeness"]
```

### End-to-End Steps

1. **Data Acquisition & Merging (`src/data_load.py`):** Download 11 NHANES `.XPT` modules for both cycles (`P_*` and `*_L`) into local `data/raw/`, left-join on `SEQN` per cycle, and tag `SURVEY_CYCLE`.
2. **Cohort & Outcome Builder (`src/cohort.py`):** Filter to adults aged `>= 20`, `BPQ020 == "No"`, and valid `BPXO` readings; compute primary (`>= 130/80 mmHg`) and sensitivity (`>= 140/90 mmHg`) targets; log inclusion/exclusion flow (expected `n = 8,299`).
3. **Temporal Split:** Separate into Training Cycle `2017–2020` (`n = 4,671`) and Held-Out Test Cycle `2021–2023` (`n = 3,628`).
4. **Preprocessing (`src/preprocess.py`):** Load allowed features from `config/features.yaml`, strictly drop all `BPXO*` / `BPQ*` / BP-derived columns, fit imputers/encoders/scalers on **training data only**, and transform the test set without refitting.
5. **Feature-Tier Ablation Modeling (`src/models.py`):** Train three Logistic Regression tiers — Tier 1 (sociodemographics only), Tier 2 (sociodemographics + dietary intake), Tier 3 (sociodemographics + dietary + routine metabolic lab biomarkers) — and `XGBoost` on the same Tier 3 feature set, all tuned with 5-fold `GroupKFold` CV by `SEQN` on the training cycle only. Select decision threshold on training data only.
6. **Out-of-Time Evaluation, Feature-Tier Comparison & Fairness Audit (`src/evaluate.py`):** Evaluate all models on `2021–2023` using ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, and calibration. Produce a structured feature-tier comparison table. Compute `SHAP` global and local explanations for `XGBoost`. Run the subgroup fairness audit reporting Sensitivity (Recall), False Negative Rate (FNR), and Positive Prediction Rate (PPR) stratified by age group (20–39, 40–59, 60+), sex, and race/ethnicity.

---

## Components and Interfaces

### `src/data_load.py`

- **`download_nhanes_modules(cycles: dict, output_dir: Path) -> None`** — Downloads `.XPT` files into `data/raw/` if not already cached.
- **`merge_cycle(cycle_name: str, raw_dir: Path) -> pd.DataFrame`** — Reads all 11 modules for a cycle via `pandas.read_sas(..., format="xport")`, left-joins on `SEQN`, drops duplicate non-key columns, appends `SURVEY_CYCLE`, and logs participant and variable counts.
- **Inputs:** CDC public URLs for `2017–March 2020` (`P_*.xpt`) and `August 2021–August 2023` (`*_L.xpt`).
- **Modules (11 per cycle):** `DEMO`, `BPXO`, `BPQ`, `DR1TOT`, `HIQ`, `DIQ`, `BMX`, `BIOPRO`, `GHB`, `HDL`, `TCHOL`.

### `src/cohort.py`

- **`build_cohort(df: pd.DataFrame) -> pd.DataFrame`** — Applies sequential inclusion filters and returns the analytic cohort with outcome columns.
- **`log_flow(df: pd.DataFrame, step: str) -> None`** — Writes participant count after each exclusion step.
- **Outputs:** DataFrame with columns `SEQN`, `SURVEY_CYCLE`, all candidate features, `MEAN_SYS_BP`, `MEAN_DIA_BP`, `target_130_80`, `target_140_90`.

### `src/preprocess.py`

- **`build_preprocessor(features_cfg: dict) -> ColumnTransformer`** — Constructs the `sklearn` pipeline from `config/features.yaml`; must be called before `.fit()`.
- **`fit_transform_train(preprocessor, X_train) -> np.ndarray`** — Fits on training data and returns transformed matrix.
- **`transform_test(preprocessor, X_test) -> np.ndarray`** — Applies the already-fitted transformer to test data; raises `NotFittedError` if called before `fit_transform_train`.

### `src/models.py`

- **`train_logistic_tier(X_train, y_train, feature_names, tier: int) -> LogisticRegression`** — Trains a regularized Logistic Regression for the specified feature tier (`1` = sociodemographics only, `2` = + dietary intake, `3` = + routine metabolic lab biomarkers). Replaces the former `model_id` interface to make the three-tier ablation structure explicit.
- **`train_xgboost(X_train, y_train, groups, cfg: dict) -> XGBClassifier`** — Tunes via 5-fold `GroupKFold` CV on the Tier 3 feature set and returns the final fitted model.
- **`select_threshold(model, X_oof, y_oof) -> float`** — Returns the binary classification threshold chosen on out-of-fold training predictions.

### `src/evaluate.py`

- **`evaluate_model(model, X_test, y_test, threshold: float) -> dict`** — Returns ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, and Brier score.
- **`plot_calibration(model, X_test, y_test, out_dir: Path) -> None`** — Saves reliability diagram to `outputs/figures/`.
- **`feature_tier_comparison(tier_results: dict, out_dir: Path) -> None`** — Accepts a dict keyed by tier label (e.g. `"LR-T1"`, `"LR-T2"`, `"LR-T3"`, `"XGB-T3"`) and saves a side-by-side ROC-AUC / PR-AUC / F1 table to `outputs/tables/feature_tier_comparison.csv` and a grouped bar chart to `outputs/figures/`.
- **`shap_analysis(model, X_test, feature_names, out_dir: Path) -> None`** — Saves beeswarm and bar plots showing global feature importance (grouped by tier: sociodemographic, dietary, metabolic lab) and at least one individual-level waterfall explanation.
- **`subgroup_fairness_audit(model, df_test, threshold: float, out_dir: Path) -> None`** — Stratifies the `2021–2023` test set by age group (20–39, 40–59, 60+), sex, and race/ethnicity. Reports Sensitivity (Recall), False Negative Rate (FNR), and Positive Prediction Rate (PPR) per subgroup. Flags any subgroup with `n < 50` or fewer than 10 positive cases as unstable and reports exact sample sizes. Saves results to `outputs/tables/subgroup_fairness.csv`.

### `config/features.yaml`

Single source of truth consumed by `preprocess.py` and `models.py`. Feature tiers are defined explicitly so `train_logistic_tier` can select the correct column subset for each tier without any hardcoding in model code:

```yaml
feature_tiers:
  tier1_sociodemographics: [RIDAGEYR, RIAGENDR, RIDRETH3, DMDEDUC2, INDFMPIR, HIQ011]
  tier2_adds_dietary: [DR1TSODI, DR1TPOTA, sodium_to_potassium_ratio, DR1TKCAL, DR1TCAFF, DR1TALCO]
  tier3_adds_metabolic: [BMXBMI, BMXWAIST, DIQ010, LBXGH, LBXGLU, LBXTR, LBDHDD, LBXTC, ...]

forbidden_prefixes: [BPXO, BPQ, MEAN_SYS, MEAN_DIA, target_]

missingness_threshold: 0.30   # open decision — confirm with team
random_state: 42
```

---

## Data Models

### Analytic Cohort DataFrame

| Column | Type | Description |
| :--- | :--- | :--- |
| `SEQN` | int | NHANES participant identifier (primary key) |
| `SURVEY_CYCLE` | str | `"2017-2020"` or `"2021-2023"` |
| `RIDAGEYR` | float | Age in years (`>= 20` after filtering) |
| `BPQ020` | int | Self-reported hypertension diagnosis (`2` = "No") |
| `BPXOSY1`–`BPXOSY3` | float | Examined systolic BP readings (dropped before model input) |
| `BPXODI1`–`BPXODI3` | float | Examined diastolic BP readings (dropped before model input) |
| `MEAN_SYS_BP` | float | Row-wise mean of available `BPXOSY1`–`BPXOSY3` (dropped before model input) |
| `MEAN_DIA_BP` | float | Row-wise mean of available `BPXODI1`–`BPXODI3` (dropped before model input) |
| `target_130_80` | int | Primary outcome: `1` if `MEAN_SYS_BP >= 130` or `MEAN_DIA_BP >= 80` |
| `target_140_90` | int | Sensitivity outcome: `1` if `MEAN_SYS_BP >= 140` or `MEAN_DIA_BP >= 90` |
| *(candidate features)* | float/int | All columns listed in `config/features.yaml` under `feature_tiers` |

**Expected cohort counts:** `n = 8,299` total (`4,671` in `2017–2020`, `3,628` in `2021–2023`). Expected primary outcome prevalence: `2,683 / 8,299 = 32.3%`.

### Feature Matrix `X`

- Shape: `(n_samples, n_features)` where columns are the union of tiers up to the tier being trained.
- **Invariant:** Zero columns match any prefix in `forbidden_prefixes`.
- Numeric columns: imputed (median, fitted on train) + standard-scaled (for Logistic Regression).
- Categorical columns: imputed (most-frequent) + one-hot encoded (`handle_unknown="ignore"`).

### Output Artifacts

| Path | Contents |
| :--- | :--- |
| `outputs/tables/missingness_summary.csv` | Missingness % per feature, overall and per cycle |
| `outputs/tables/table1.csv` | Table 1 (no participant-level data) |
| `outputs/tables/logistic_regression_ors.csv` | Odds ratios with 95% CI for LR Tier 3 |
| `outputs/tables/feature_tier_comparison.csv` | ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, Brier score for all four models (LR-T1, LR-T2, LR-T3, XGB-T3) on CV and test |
| `outputs/tables/model_comparison.csv` | ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, Brier score (CV vs. Test) |
| `outputs/tables/subgroup_fairness.csv` | Per-subgroup Sensitivity, FNR, PPR, and ROC-AUC with sample sizes; subgroups: age group (20–39, 40–59, 60+), sex, race/ethnicity |
| `outputs/tables/sensitivity_140_90.csv` | Full metric comparison under the `>= 140/90 mmHg` threshold |
| `outputs/figures/` | ROC/PR curves, calibration plots, feature-tier comparison bar chart, SHAP plots (grouped by tier), fairness charts |

---

## Error Handling

| Scenario | Detection Point | Response |
| :--- | :--- | :--- |
| `.XPT` file download fails | `data_load.py` | Raise `RuntimeError` with the URL and HTTP status; do not proceed to merge |
| Cohort count deviates from `n = 8,299` | `cohort.py` | Log a warning with the actual count and the first diverging filter step; do not raise — allow the pipeline to continue with an explanation |
| A `forbidden_prefix` column is found in `X` | `preprocess.py` | Raise `ValueError` listing the offending columns before any model is trained |
| `transform_test` called before `fit_transform_train` | `preprocess.py` | Raise `sklearn.exceptions.NotFittedError` |
| A candidate feature is missing in one cycle | `data_load.py` | Log the feature name and affected cycle; handle per the decision in `config/features.yaml` (default: drop from both cycles) |
| Feature missingness exceeds `missingness_threshold` | `eda.py` | Flag in `outputs/tables/missingness_summary.csv` and log a warning; exclusion confirmed by the team via `config/features.yaml` |
| A tier column subset is empty after leakage filtering | `models.py` | Raise `ValueError` naming the tier and the removed columns before training begins |
| Any `pytest` test fails | `tests/test_pipeline.py` | The pipeline must not produce final results until all tests pass (enforced by running `pytest -v` as a prerequisite step) |

---

## Correctness Properties

### Property 1: No SEQN overlap
**Validates: Requirements 8, 10**
Every participant ID appears in exactly one cycle; the training set (`2017–2020`) and test set (`2021–2023`) are fully disjoint.

### Property 2: Zero BP leakage
**Validates: Requirements 3, 10**
No column matching `BPXO*`, `BPQ*`, `MEAN_SYS*`, `MEAN_DIA*`, or `target_*` may appear in the model input matrix `X` at any tier.

### Property 3: Train-only preprocessing fit
**Validates: Requirements 4, 8**
All imputers, encoders, and scalers are fitted exclusively on the `2017–2020` training data; the `2021–2023` test set receives only `.transform()` calls.

### Open Design Decisions (Linked to `requirements.md`)

These parameters are isolated in `config/features.yaml` so the team can finalize them without rewriting pipeline code:

1. **Missingness Strategy & Cutoff:** Default planned — median/mode imputation (fitted on train only) + exclude features with `> 30%` missingness (to confirm with team).
2. **Survey Weights:** Default planned — use NHANES examination weights (`WTMECPRP` / `WTMEC2YR`) for descriptive Table 1 prevalence; confirm whether unweighted or weighted training is preferred for `XGBoost`.
3. **Cycle-Specific Features:** Default planned — drop features collected in only one cycle to preserve strict temporal comparability.
4. **Decision Threshold Rule:** Default planned — maximize Youden's J (`Sensitivity + Specificity - 1`) on `2017–2020` CV out-of-fold predictions (or fix Sensitivity at `0.80` for screening).
5. **Diabetes / HbA1c Leakage Check:** Verify during EDA whether self-reported diabetes treatment introduces proxy leakage or remains a legitimate routine clinical predictor.

---

## Testing Strategy

Automated `pytest` suite in `tests/test_pipeline.py`. All tests must pass before any final metrics or figures are reported.

| Test | Requirement | Assertion |
| :--- | :--- | :--- |
| `test_no_seqn_overlap` | Req 8, Req 10 | `set(train["SEQN"]).isdisjoint(set(test["SEQN"]))` |
| `test_no_bp_leakage` | Req 3, Req 10 | Zero columns in `X` match `BPXO*`, `BPQ*`, `MEAN_SYS*`, `MEAN_DIA*`, or `target_*` at every tier |
| `test_cohort_criteria_and_counts` | Req 1, Req 10 | All rows satisfy `RIDAGEYR >= 20`, `BPQ020 == 2`, non-null BP; counts match documented cohort |
| `test_plausible_ranges` | Req 10 | Age in `[20, 120]`, BMI in `[10, 100]`, Systolic BP in `[60, 260]`, Diastolic BP in `[30, 160]`, HbA1c in `[3, 20]` |
| `test_missing_data_handling` | Req 4, Req 10 | Preprocessed matrices contain no `NaN` or `inf` values |
| `test_binary_target_integrity` | Req 2 | Target values are strictly `{0, 1}` with zero missing values |
| `test_feature_tier_ablation` | Req 6, Req 7 | Tier 1 ⊂ Tier 2 ⊂ Tier 3 column sets; each tier's feature matrix contains exactly the columns declared in `config/features.yaml` for that tier |
| `test_fairness_metrics_complete` | Req 9 | `subgroup_fairness.csv` contains Sensitivity, FNR, and PPR columns for every combination of age group (20–39, 40–59, 60+), sex, and race/ethnicity subgroup, with no missing metric values for stable subgroups (`n >= 50`) |
