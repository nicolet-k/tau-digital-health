> **Full Project Results & Evaluation Report:** See [REPORT.md](REPORT.md)

# Screening for Undiagnosed Hypertension in NHANES 2017–2023

This project builds a machine learning pipeline to identify adults with undiagnosed hypertension (≥130/80 mmHg, self-reported diagnosis absent) using NHANES survey cycles 2017–2023. The pipeline benchmarks Logistic Regression against XGBoost across three feature tiers — sociodemographic only, plus dietary intake, plus routine metabolic labs — and includes SHAP-based explainability and a mandatory subgroup fairness audit across age, sex, and race/ethnicity strata. Models are trained on the 2017–2020 cycle and evaluated on the held-out 2021–2023 cycle to enforce temporal validation.

## Team

Nicole Tesla Kreimer, Erna Jiraskova, Pavel Eidelman

## Repository structure

```text
tau-digital-health/
├── config/
│   └── features.yaml          # Feature tier definitions and random seed
├── src/
│   ├── data_load.py           # Download and merge NHANES XPT modules
│   ├── cohort.py              # Build analytic cohort and label outcomes
│   ├── eda.py                 # Missingness summary and Table 1
│   ├── preprocess.py          # Temporal split and leakage audit
│   ├── models.py              # Train LR (tiers 1–3) and XGBoost
│   ├── evaluate.py            # Metrics, plots, SHAP, fairness audit
│   └── tabpfn_benchmark.py    # TabPFN-T3 & ensemble benchmark vs XGB-T3
├── tests/
├── outputs/
│   ├── tables/
│   └── figures/
├── data/                      # gitignored — not committed
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.10+

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Data download

The pipeline downloads NHANES XPT files automatically on first run and caches them in `data/raw/`. Subsequent runs skip files that are already present. The `data/` directory is excluded from git.

If you prefer to download manually, retrieve the following modules from [CDC NHANES](https://wwwn.cdc.gov/nchs/nhanes/):

| Cycle | Prefix | Modules |
|---|---|---|
| 2017–2020 | `P_` | DEMO, BPXO, BPQ, DR1TOT, HIQ, DIQ, BMX, BIOPRO, GHB, HDL, TCHOL |
| 2021–2023 | `_L` | DEMO, BPXO, BPQ, DR1TOT, HIQ, DIQ, BMX, BIOPRO, GHB, HDL, TCHOL |

Place the `.xpt` files in `data/raw/`.

## Running the pipeline

Run steps in order:

```bash
# Step 1: Download and merge NHANES modules (all 11 per cycle)
python src/data_load.py

# Step 2: Build analytic cohort and label outcomes
python src/cohort.py

# Step 3: Run EDA (missingness summary + Table 1)
python src/eda.py

# Step 4: Run preprocessing check (temporal split + leakage audit)
python src/preprocess.py

# Step 5: Train all models (LR tiers 1-3, XGBoost with CV)
python src/models.py

# Step 6: Evaluate models, generate all outputs (plots, tables, SHAP, fairness)
python src/evaluate.py
```

## Running the test suite

```bash
# Run all tests (must all pass before trusting final results)
pytest tests/ -v

# Run a specific test
pytest tests/test_pipeline.py::test_no_bp_leakage -v
```

## Expected outputs

After a full pipeline run:

**`outputs/tables/`**
- `missingness_summary.csv`
- `table1.csv`
- `logistic_regression_ors.csv`
- `feature_tier_comparison.csv`
- `auc_differences.csv`
- `subgroup_fairness.csv`
- `sensitivity_140_90.csv`
- `tabpfn_comparison.csv`

**`outputs/figures/`**
- `roc_curves.png`, `pr_curves.png`, `calibration_curves.png`
- `shap_beeswarm.png`, `shap_bar.png`, `shap_waterfall_sample0.png`

## Reproducibility

Random seed 42 is set in `config/features.yaml` and passed to all models and cross-validation splitters.

### TabPFN Comparative Benchmark

As part of the core evaluation pipeline, we benchmark the baseline `XGB-T3` model against the `TabPFN-T3` foundation model and ensemble methods (`50/50 Blend` and `Logistic Regression Stacking`). This generates `outputs/tables/tabpfn_comparison.csv`:

1. Ensure the analytic cohort has been generated (`data/processed/cohort_analytic.parquet`).
2. Accept the **TabPFN-3.5** non-commercial license and generate an API key at [ux.priorlabs.ai](https://ux.priorlabs.ai).
3. Export your token and run the benchmark (GPU runtime recommended, e.g., Google Colab T4):

```bash
export TABPFN_TOKEN="<your-prior-labs-api-key>"
python src/tabpfn_benchmark.py 
```

## Important notes

- `data/` is gitignored — raw NHANES files are never committed to version control.
- All preprocessing transformers (imputers, scalers, encoders) are fitted exclusively on the 2017–2020 training cycle to prevent leakage.
- The decision threshold is selected on 2017–2020 out-of-fold predictions using Youden's J statistic, then applied unchanged to the 2021–2023 test cycle.

## Results & Discussion

### 1. Feature-Tier Ablation & Model Comparison (2017–2020 CV vs. 2021–2023 Out-of-Time Test)
To evaluate the incremental value of dietary intake and routine metabolic laboratory biomarkers over sociodemographics alone, models were trained on NHANES 2017–2020 ($n = 4,671$) and evaluated out-of-time on NHANES 2021–2023 ($n = 3,628$; $1,139$ undiagnosed hypertension cases, $31.4\%$ prevalence):

| Model & Feature Tier | Split | Threshold | ROC-AUC | PR-AUC | F1 | Sensitivity | Specificity | Brier Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LR-T1** (Sociodemographics only) | CV (2017–20) | 0.490 | 0.696 | 0.502 | 0.547 | 0.644 | 0.650 | 0.221 |
| **LR-T1** (Sociodemographics only) | **Test (2021–23)** | 0.490 | **0.646** | **0.421** | **0.493** | **0.630** | **0.576** | **0.238** |
| **LR-T2** (+ Dietary intake) | CV (2017–20) | 0.465 | 0.700 | 0.507 | 0.551 | 0.685 | 0.604 | 0.220 |
| **LR-T2** (+ Dietary intake) | **Test (2021–23)** | 0.465 | **0.651** | **0.431** | **0.512** | **0.677** | **0.557** | **0.235** |
| **LR-T3** (+ Clinical & metabolic labs) | CV (2017–20) | 0.465 | 0.728 | 0.526 | 0.584 | 0.733 | 0.617 | 0.211 |
| **LR-T3** (+ Clinical & metabolic labs) | **Test (2021–23)** | 0.465 | **0.696** | **0.480** | **0.538** | **0.709** | **0.575** | **0.221** |
| **XGB-T3** (Full feature set) | CV (2017–20) | 0.322 | 0.730 | 0.524 | 0.590 | 0.751 | 0.608 | 0.191 |
| **XGB-T3** (Full feature set) | **Test (2021–23)** | 0.322 | **0.691** | **0.470** | **0.545** | **0.742** | **0.551** | **0.196** |

**Key Findings:**
* **Value of Metabolic & Clinical Features:** Adding self-reported dietary intake (`LR-T2`) provided only a modest gain over sociodemographics (`+0.005` ROC-AUC on 2021–2023), whereas adding routine clinical and metabolic laboratory biomarkers (`LR-T3`) yielded a substantial improvement (`+0.045` ROC-AUC over `LR-T2` and `+0.050` ROC-AUC over `LR-T1`, from `0.646` to `0.696`, and `+0.059` PR-AUC, from `0.421` to `0.480`).
* **Logistic Regression vs. XGBoost:** Consistent with Ihenetu et al. (*JMIR*, 2026), overall discrimination (`ROC-AUC` `0.691` vs. `0.696`; $\Delta = -0.005$, 95% CI: $-0.013$ to $0.003$) was statistically indistinguishable between `XGBoost` and regularized multivariable `Logistic Regression`. However, `XGB-T3` achieved superior probability calibration (`Brier = 0.196` vs. `0.221`) and higher screening sensitivity (`74.2%` vs. `70.9%`) at slightly lower specificity (`55.1%` vs. `57.5%`), which is an acceptable trade-off for low-cost initial blood pressure screening.
* **Temporal Generalization:** All models experienced a consistent `~0.03–0.05` ROC-AUC drop when moving from 2017–2020 cross-validation to the post-pandemic 2021–2023 cycle, underscoring the necessity of temporal validation over random train/test splits.

---

### 2. Subgroup Fairness Audit (`XGB-T3` on 2021–2023 Test Cohort, $n = 3,628$)
All demographic strata met stability thresholds ($n \ge 211$, $n_{\text{positive}} \ge 55$):

| Dimension | Subgroup | $N$ | Positive Cases | Sensitivity (Recall) | Specificity | False Negative Rate (FNR) | Positive Prediction Rate (PPR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Age Group** | 20–39 | 1,328 | 273 | **35.2%** | 90.6% | **64.8%** | 14.7% |
| **Age Group** | 40–59 | 1,094 | 364 | **72.0%** | 50.8% | **28.0%** | 56.8% |
| **Age Group** | 60+ | 1,206 | 502 | **97.0%** | 6.3% | **3.0%** | 95.1% |
| **Sex** | Female | 2,030 | 553 | **69.4%** | 61.9% | **30.6%** | 46.6% |
| **Sex** | Male | 1,598 | 586 | **78.7%** | 45.1% | **21.3%** | 63.6% |
| **Race/Ethnicity** | Mexican American | 271 | 74 | **66.2%** | 66.0% | **33.8%** | 42.8% |
| **Race/Ethnicity** | Non-Hispanic Asian | 211 | 55 | **67.3%** | 66.7% | **32.7%** | 42.2% |
| **Race/Ethnicity** | Non-Hispanic Black | 348 | 127 | **70.1%** | 54.8% | **29.9%** | 54.3% |
| **Race/Ethnicity** | Non-Hispanic White | 2,187 | 711 | **76.4%** | 50.3% | **23.6%** | 58.3% |
| **Race/Ethnicity** | Other Hispanic | 381 | 99 | **72.7%** | 64.9% | **27.3%** | 44.9% |
| **Race/Ethnicity** | Other/Multi-Racial | 230 | 73 | **75.3%** | 57.3% | **24.7%** | 53.0% |

**Clinical & Equity Implications:**
* **Severe Age-Group Disparity:** Mirroring the UK NHS case-finding audit by Ihenetu et al. (2026), our model is strongly driven by age—flagging `95.1%` of adults aged `60+` (`97.0%` sensitivity, `6.3%` specificity) while missing `64.8%` of undiagnosed cases among younger adults aged `20–39` (`35.2%` sensitivity). Deploying a single global probability threshold would systematically under-screen younger adults; future clinical implementations should apply **age-stratified thresholds**.
* **Sex & Racial/Ethnic Gaps:** Sensitivity was `9.3` percentage points lower in females than males (`69.4%` vs. `78.7%`) and lowest among Mexican American adults (`66.2%` sensitivity, `33.8%` FNR), highlighting the importance of subgroup monitoring before clinical deployment.

---

## AI-Use Statement (Transparency, Accountability & Ownership)
In accordance with course guidelines on responsible AI usage:
* **Tools Used:** Kiro (spec-driven IDE agent) and LLM assistants (Gemini) were used to structure the specification files (`requirements.md`, `design.md`, `tasks.md`), generate modular Python scripts (`src/`), draft initial `pytest` validation suites (`tests/test_pipeline.py`), and assist with troubleshooting environment/dependency issues.
* **Human Verification & Accountability:** All clinical definitions, feature exclusions (preventing blood pressure leakage), literature citations (`PMC10710553` and `PMC13577441`), pipeline executions, physiological range bounds in `pytest` (e.g., adjusting `LBXGH` lower bound to `2.0%` after inspecting real NHANES laboratory distributions), and final output tables/figures were independently reviewed, executed, and verified by the team members. All team members understand the pipeline architecture, code logic, and empirical findings presented in this repository.
