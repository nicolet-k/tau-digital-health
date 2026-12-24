# Project Literature Context & Methodological Anchors

When designing the pipeline, selecting features, defining evaluation metrics, or writing code in `design.md` and `tasks.md`, align the implementation with these two foundational papers:

## 1. Paper 1 — Data Feasibility & Modeling (`papers/` / PMC10710553)
- **Domain & Dataset:** NHANES adult population using the >=130/80 mmHg hypertension threshold, dietary intake variables, and demographics.
- **Core Methods:** Gradient boosting (`XGBoost`) paired with `SHAP` feature-level explainability.
- **How our project builds on it:** We apply `XGBoost` + `SHAP` on NHANES (2017–2023), but restrict the cohort strictly to **undiagnosed** adults (`BPQ020 == "No"`), add routine metabolic lab markers, and enforce temporal validation across survey cycles.

## 2. Paper 2 — Clinical Case-Finding & Equity (Ihenetu et al., JMIR 2026 / PMC13577441)
- **Domain & Question:** Evaluation of a deployed UK NHS machine-learning model for identifying **undiagnosed hypertension** against a simpler logistic regression baseline.
- **Key Findings to Replicate/Compare:** Complex ML models can perform similarly to logistic regression on basic sociodemographic inputs alone, and predictions can exhibit severe age-group disparities (e.g., under-predicting younger adults).
- **How our project builds on it:**
  1. Always benchmark `XGBoost` directly against a multivariable **Logistic Regression** baseline.
  2. Test whether adding dietary intake and metabolic lab markers improves discrimination (`ROC-AUC`, `PR-AUC`, sensitivity/recall) over sociodemographic features alone.
  3. Run a mandatory **subgroup fairness audit** across age, sex, and race/ethnicity strata.
