# Requirements Document

## Introduction

This project builds and evaluates an explainable machine learning classifier that identifies **undiagnosed hypertension** among US adults, using **NHANES 2017–2023** data.

**Research Question:** Among adults with no prior diagnosis of hypertension in NHANES 2017–2023, how accurately can an explainable machine learning model trained on routine demographic, dietary, anthropometric, and metabolic laboratory features identify undiagnosed hypertension, and does its performance generalize across survey cycles?

**Team:** Nicole Tesla Kreimer, Erna Jiraskova, Pavel Eidelman

---

## Glossary

- **Undiagnosed hypertension:** Participant reports no prior diagnosis of high blood pressure (`BPQ020 = "No"`) but has mean examination blood pressure `≥ 130/80 mmHg`.
- **Normotensive:** Same self-report (`BPQ020 = "No"`), mean examination blood pressure `< 130/80 mmHg`.
- **Cycle:** An NHANES survey period. Training cycle = `2017–2020`; test cycle = `2021–2023`.
- **Leakage:** Any information in the model input that reveals the outcome or links train and test participants.

---

## Requirements

### Requirement 1: Cohort Definition
**User Story:** As a researcher, I want a clearly defined analytic cohort, so that results apply to a well-specified population.

**Acceptance Criteria:**
1. **WHEN** the NHANES files are merged **THEN** the system **SHALL** join all component files on participant ID (`SEQN`) and record the number of participants and variables after the merge.
2. **WHEN** the cohort is built **THEN** the system **SHALL** keep only participants aged `≥ 20` years, with `BPQ020 = "No"`, and with valid examination blood pressure readings.
3. **WHEN** the cohort is built **THEN** the system **SHALL** log the participant count after each exclusion step (flow of inclusion/exclusion).
4. **WHEN** the cohort is complete **THEN** the system **SHALL** verify that it contains **8,299 participants** (4,671 in `2017–2020` and 3,628 in `2021–2023`), and **SHALL** report and explain any difference.

---

### Requirement 2: Outcome Definition
**User Story:** As a researcher, I want an objective, reproducible outcome label, so that "undiagnosed" cases are identified by measurement and not by self-report.

**Acceptance Criteria:**
1. **WHEN** labelling the outcome **THEN** the system **SHALL** compute mean systolic and mean diastolic blood pressure from the valid examination readings (`BPXO` variables).
2. **WHEN** mean BP is `≥ 130 mmHg` systolic **OR** `≥ 80 mmHg` diastolic **THEN** the system **SHALL** label the participant as undiagnosed hypertension (`1`); otherwise normotensive (`0`).
3. **WHEN** the primary analysis is run **THEN** the system **SHALL** report the outcome prevalence (expected `2,683 / 8,299 = 32.3%`).
4. **WHEN** the sensitivity analysis is run **THEN** the system **SHALL** repeat the labelling and modelling with the `≥ 140/90 mmHg` threshold and report results next to the primary analysis.

---

### Requirement 3: Feature Set and Leakage Prevention
**User Story:** As a researcher, I want the model to use only routine, non-blood-pressure predictors, so that the screening tool is realistic and not trivially leaking the outcome.

**Acceptance Criteria:**
1. The system **SHALL** use these feature groups as candidate inputs:
   - **Demographics:** age, sex, race/ethnicity
   - **Socioeconomic/access:** education, family income-to-poverty ratio, health insurance
   - **Dietary intake:** daily sodium, potassium, sodium-to-potassium ratio, total calories, caffeine, alcohol
   - **Clinical/anthropometric/laboratory:** BMI, waist circumference, diabetes status, HbA1c, serum glucose, triglycerides, HDL cholesterol, total cholesterol, liver and kidney biochemistry markers
2. The system **SHALL** exclude every blood pressure reading and any variable derived from blood pressure from the model inputs.
3. **WHEN** the feature list is finalized **THEN** the system **SHALL** store it in one configuration file and **SHALL** use only that list for training and evaluation.
4. **IF** a candidate feature is recorded only after, or as a consequence of, a hypertension diagnosis or treatment **THEN** the system **SHALL** exclude it and document the reason.

---

### Requirement 4: Missing Data
**User Story:** As a researcher, I want a documented strategy for missing values, so that results are not biased by silent data loss.

**Acceptance Criteria:**
1. **WHEN** data are loaded **THEN** the system **SHALL** report the percentage of missing values per feature, overall and per cycle.
2. **WHEN** handling missing values **THEN** the system **SHALL** apply the chosen strategy (see *Open Decisions*) using parameters fitted on the training data only.
3. **IF** a feature is missing in more than the agreed threshold of participants **THEN** the system **SHALL** flag it for exclusion and document the decision.
4. **WHEN** a feature was not collected in one of the two cycles **THEN** the system **SHALL** report it and handle it explicitly.

---

### Requirement 5: Descriptive Analysis
**User Story:** As a researcher, I want descriptive statistics of the cohort, so that readers understand who is in the data.

**Acceptance Criteria:**
1. **WHEN** the cohort is final **THEN** the system **SHALL** produce a **Table 1** comparing undiagnosed hypertensive and normotensive adults across demographic, dietary, socioeconomic, and metabolic variables.
2. **WHEN** estimating prevalence **THEN** the system **SHALL** report both unweighted and survey-weighted estimates, and **SHALL** state which survey weights were used.
3. **WHEN** Table 1 is produced **THEN** the system **SHALL** save it as a file in the repository (no raw data).

---

### Requirement 6: Baseline Model
**User Story:** As a researcher, I want an interpretable baseline, so that I can show whether machine learning adds value.

**Acceptance Criteria:**
1. The system **SHALL** fit a regularized multivariable logistic regression, first with demographics only, then with the full feature set.
2. **WHEN** the baseline is fitted **THEN** the system **SHALL** report odds ratios with 95% confidence intervals.
3. **WHEN** the baseline is evaluated **THEN** the system **SHALL** report ROC-AUC and PR-AUC as the benchmark for the ML model.

---

### Requirement 7: Machine Learning Model and Explainability
**User Story:** As a researcher, I want a gradient boosting model with explanations, so that I can capture non-linear effects and understand what drives predictions.

**Acceptance Criteria:**
1. The system **SHALL** train an `XGBoost` classifier on the same training data and features as the baseline.
2. **WHEN** tuning hyperparameters **THEN** the system **SHALL** use cross-validation grouped by participant (`SEQN`) within the training cycle only.
3. **WHEN** the final model is trained **THEN** the system **SHALL** compute `SHAP` values and produce global importance plots and at least one individual-level explanation.
4. **WHEN** results are reported **THEN** the system **SHALL** compare `XGBoost` directly to the logistic regression baseline.

---

### Requirement 8: Temporal Validation
**User Story:** As a researcher, I want to test the model on a later survey cycle, so that I know whether it generalizes beyond the data it was trained on.

**Acceptance Criteria:**
1. The system **SHALL** train on NHANES `2017–2020` (`n = 4,671`) and evaluate on NHANES `2021–2023` (`n = 3,628`).
2. **WHEN** evaluating on the test cycle **THEN** the system **SHALL NOT** use test-cycle data for training, feature selection, imputation fitting, or hyperparameter tuning.
3. **WHEN** reporting results **THEN** the system **SHALL** show performance on the training cycle (cross-validated) and on the test cycle side by side.

---

### Requirement 9: Evaluation Metrics and Subgroup Fairness
**User Story:** As a researcher, I want complete metrics and subgroup checks, so that accuracy is not misleading and no group is silently under-served.

**Acceptance Criteria:**
1. **WHEN** a model is evaluated **THEN** the system **SHALL** report ROC-AUC, PR-AUC, F1-score, sensitivity, specificity, and a calibration plot.
2. **WHEN** the decision threshold is chosen **THEN** the system **SHALL** choose it on training data only and document the rule.
3. **WHEN** subgroup analysis is run **THEN** the system **SHALL** report sensitivity and specificity by age group, sex, and race/ethnicity.
4. **IF** a subgroup is too small for a stable estimate **THEN** the system **SHALL** flag it and report the sample size.

---

### Requirement 10: Pipeline Testing
**User Story:** As a researcher, I want automated tests, so that leakage and data errors are caught before they reach the results.

**Acceptance Criteria:**
1. The system **SHALL** include `pytest` tests, written and reviewed by the team, that verify:
   - No `SEQN` appears in both training and test sets
   - No blood pressure variable is among the model input features
   - Physiological and questionnaire values are within plausible ranges
   - Missing values are handled as specified in Requirement 4
   - The cohort counts match Requirement 1
2. **WHEN** the test suite is run **THEN** all tests **SHALL** pass before any final results are reported.

---

### Requirement 11: Reproducibility and Deliverables
**User Story:** As a team, we want a reproducible project, so that others can rerun and check our work.

**Acceptance Criteria:**
1. The system **SHALL NOT** commit raw NHANES data or credentials to the repository (`data/` is in `.gitignore`).
2. **WHEN** a new user clones the repository **THEN** the `README.md` **SHALL** explain how to download the data and run the pipeline end to end.
3. The system **SHALL** fix random seeds so that results are reproducible.
4. **WHEN** the project is submitted **THEN** the team **SHALL** include the final report and a statement describing how AI tools were used.

---

## Open Decisions
*(Team to resolve before freezing requirements)*

- [ ] **Missing data strategy:** Complete-case, median/mode imputation, or multiple imputation? Maximum missingness allowed per feature?
- [ ] **Survey weights:** Which weight variable for the combined `2017–2023` data, and are weights used only in descriptives or also in model training?
- [ ] **Features not available in both cycles:** How are they handled?
- [ ] **Decision threshold rule:** For example, fixed sensitivity target, or maximum Youden index on training data?
- [ ] **Diabetes status and HbA1c:** Confirm they are not affected by treatment in a way that leaks the outcome.
