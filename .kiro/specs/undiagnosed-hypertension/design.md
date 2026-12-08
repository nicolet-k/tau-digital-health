# Design Document: Screening for Undiagnosed Hypertension (NHANES 2017–2023)

## 1. Overview & Architecture

This document translates the project requirements into a modular, reproducible Python pipeline running on standard CPU hardware. The pipeline processes raw NHANES `.XPT` files locally, enforces strict anti-leakage boundaries between the training cycle (`2017–2020`) and the held-out test cycle (`2021–2023`), trains an interpretable baseline alongside an explainable gradient boosting model, and verifies all assumptions via automated `pytest` tests.

### End-to-End Data Flow

```text
[CDC NHANES .XPT Files (Local data/raw/)]
        │  11 modules × 2 cycles (P_* and *_L)
        ▼
[1. Data Acquisition & Merging (src/data_load.py)]
        │  Left join on SEQN per cycle + tag SURVEY_CYCLE
        ▼
[2. Cohort & Outcome Builder (src/cohort.py)]
        │  Filter: age >= 20, BPQ020 == "No", valid BPXO
        │  Target: >=130/80 mmHg (primary), >=140/90 mmHg (sensitivity)
        │  Log inclusion/exclusion flow (expected n = 8,299)
        ▼
[3. Temporal Split] ───────────────────────────────────────┐
        │                                                  │
        ▼                                                  ▼
[Train Cycle: 2017–2020 (n = 4,671)]            [Test Cycle: 2021–2023 (n = 3,628)]
        │                                                  │
        ▼                                                  │
[4. Preprocessing Pipeline (src/preprocess.py)]            │
  • Load allowed features from config/features.yaml        │
  • Strictly drop all BPXO* / BPQ* / BP-derived columns    │
  • Fit imputer / encoder / scaler on TRAIN ONLY ─────────►│ Transform TEST ONLY
        │                                                  │
        ▼                                                  ▼
[5. Modeling (src/models.py)]                   [6. Out-of-Time Evaluation (src/evaluate.py)]
  • Baseline: Logistic Regression (Demo / Full)   • ROC-AUC, PR-AUC, F1, Sens, Spec, Calibration
  • ML Model: XGBoost (GroupKFold CV on SEQN)     • SHAP global + individual explanations
  • Select decision threshold on TRAIN ONLY ─────►• Subgroup fairness audit (age, sex, race)
