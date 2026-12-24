# Screening for Undiagnosed Hypertension in NHANES 2017–2023

This project builds a machine learning pipeline to identify adults with undiagnosed hypertension (≥130/80 mmHg, self-reported diagnosis absent) using NHANES survey cycles 2017–2023. The pipeline benchmarks Logistic Regression against XGBoost across three feature tiers — sociodemographic only, plus dietary intake, plus routine metabolic labs — and includes SHAP-based explainability and a mandatory subgroup fairness audit across age, sex, and race/ethnicity strata. Models are trained on the 2017–2020 cycle and evaluated on the held-out 2021–2023 cycle to enforce temporal validation.

## Team

Nicole Tesla Kreimer, Erna Jiraskova, Pavel Eidelman

## Repository structure

```
tau-digital-health/
├── config/
│   └── features.yaml          # Feature tier definitions and random seed
├── src/
│   ├── data_load.py           # Download and merge NHANES XPT modules
│   ├── cohort.py              # Build analytic cohort and label outcomes
│   ├── eda.py                 # Missingness summary and Table 1
│   ├── preprocess.py          # Temporal split and leakage audit
│   ├── models.py              # Train LR (tiers 1–3) and XGBoost
│   └── evaluate.py            # Metrics, plots, SHAP, fairness audit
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
- `subgroup_fairness.csv`
- `sensitivity_140_90.csv`

**`outputs/figures/`**
- `roc_curves.png`, `pr_curves.png`, `calibration_curves.png`
- `shap_beeswarm.png`, `shap_bar.png`, `shap_waterfall_sample0.png`

## Reproducibility

Random seed 42 is set in `config/features.yaml` and passed to all models and cross-validation splitters.

## Important notes

- `data/` is gitignored — raw NHANES files are never committed to version control.
- All preprocessing transformers (imputers, scalers, encoders) are fitted exclusively on the 2017–2020 training cycle to prevent leakage.
- The decision threshold is selected on 2017–2020 out-of-fold predictions using Youden's J statistic, then applied unchanged to the 2021–2023 test cycle.
