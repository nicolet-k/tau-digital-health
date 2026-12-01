# Screening for Undiagnosed Hypertension Using Explainable Machine Learning on NHANES 2017–2023
## Team: 
- Nicole Tesla Kreimer
- Erna Jiraskova
- Pavel Eidelman

---

## Dataset  
### Source: NHANES (open dataset)  
### Size:  
| Population | N |
|---|---:|
| Total participants (all ages) | 27,493 |
| Merged variables (columns) | 344 |
| Analytic cohort (Adults ≥20, no prior HTN diagnosis, valid BP) | 8,299 |
| 2017–2020 cycle | 4,671 |
| 2021–2023 cycle | 3,628 |
| Undiagnosed Hypertension (mean BP ≥130/80 mmHg) | 2,683 (32.3%) |
| Normotensive (mean BP <130/80 mmHg) | 5,616 (67.7%) |

### Key Variables:
- **Outcome & Cohort:** Adults (age ≥20) reporting no prior diagnosis of high blood pressure (`BPQ020 = "No"`), labeled by objective mean clinical examination blood pressure (`BPXO` ≥130/80 mmHg = Undiagnosed Hypertension; sensitivity analysis at ≥140/90 mmHg). All blood pressure readings are strictly excluded from input features to prevent target leakage.
- **Candidate features:** Demographics (age, sex, race/ethnicity), socioeconomic/access factors (education, family income-to-poverty ratio, health insurance), dietary intake (daily sodium, potassium, sodium-to-potassium ratio, total calories, caffeine, alcohol), and clinical/anthropometric/laboratory measures (BMI, waist circumference, diabetes status, HbA1c, serum glucose, triglycerides, HDL & total cholesterol, and liver/kidney biochemistry markers).

## Research question:  
Among adults with no prior diagnosis of hypertension in NHANES 2017–2023, how accurately can an explainable machine learning model trained on routine demographic, dietary, anthropometric, and metabolic laboratory features identify undiagnosed hypertension, and does its performance generalize across survey cycles?

## Literature background:

### Paper 1, same data: 
**Shapely additive values can effectively visualize pertinent covariates in machine learning when predicting hypertension.**
([PMC10710553](https://pmc.ncbi.nlm.nih.gov/articles/PMC10710553/))  

| Field | Summary |
|---|---|
| **Question** | Can an explainable gradient boosting model (`XGBoost` + `SHAP`) predict hypertension and quantify the relative contributions of nutritional vs. demographic covariates? |
| **Data** | NHANES (Jan 2017-Mar 2020, N = 9,650) adult participants with dietary and demographic covariates; hypertension defined as BP ≥130/80 mmHg. |
| **Method** | `XGBoost` binary classification paired with Shapley Additive Explanations (`SHAP`) values. |
| **Validation** | Internal train/test evaluation within NHANES; no out-of-time validation across post-2020 cycles. Random 80:20 split (7,720 train / 1,930 test). |
| **Result** | Nutritional covariates (sodium, caffeine, potassium, alcohol, calories) contributed 37% and demographic covariates contributed 63% to overall model predictions. |
| **Left open** | Predicted *overall* hypertension (mixing already-diagnosed and undiagnosed patients) rather than isolating *undiagnosed* cases, omitted routine metabolic lab biomarkers, and did not test temporal generalization across post-2020 cycles. |

### Paper 2, related\same question:
**Modeled state-level estimates of hypertension prevalence and undiagnosed hypertension among US adults during 2013–2015.**
([PMC8031025](https://pmc.ncbi.nlm.nih.gov/articles/PMC8031025/))

| Field | Summary |
|---|---|
| **Question** | Can NHANES-fitted models estimate state-level hypertension and undiagnosed hypertension prevalence from BRFSS survey data? |
| **Data** | NHANES 2011–2014 adult participants reporting no prior diagnosis of hypertension. |
| **Method** | Stratified multivariable logistic regression models. |
| **Validation** | Model-based post-stratification and external survey benchmarking; no non-linear ML models or temporal evaluation on recent cycles. |
| **Result** | Demonstrated that undiagnosed hypertension can be predicted from demographic and health covariates, with consistently higher undiagnosed prevalence among men than women. |
| **Left open** | Relied on older NHANES cycles (2011–2014), the older 140/90 mmHg threshold, and linear logistic regression only—without non-linear ML, dietary/laboratory predictors, or individual-level explainability. |

**The gap our project fills:** Existing NHANES machine learning studies predict *all* hypertension (mixing diagnosed and undiagnosed individuals) using random data splits, while prior undiagnosed-hypertension models rely on older survey cycles and linear regression without dietary or laboratory biomarkers. Our project builds and evaluates a leakage-free, explainable binary classifier (`XGBoost` + `SHAP`) specifically for **undiagnosed hypertension** on recent NHANES data (2017–2023), validated temporally across survey cycles and audited for subgroup fairness.
  
## Approach:
### Descriptive Analysis 
Descriptive epidemiology (weighted and unweighted) to estimate the prevalence of undiagnosed hypertension and compare demographic, dietary, socioeconomic, and metabolic distributions between undiagnosed hypertensive and normotensive adults.  
### Baseline Model: 
Regularized multivariable logistic regression using demographics followed by full clinical, dietary, and laboratory features to establish an interpretable statistical benchmark (odds ratios, 95% CIs, baseline ROC-AUC and PR-AUC).
### Machine Learning & Explainability: 
Compare multivariable logistic regression with tree-based classification models such as gradient boosting (`XGBoost`) to capture non-linear relationships and interactions (e.g., age × BMI × sodium/potassium intake), paired with predictor importance and `SHAP` analysis to interpret global and individual features driving predictions.  
  
## Validation Strategy:
### Temporal Validation: 
Train models on NHANES 2017–2020 (n = 4,671) and evaluate out-of-time generalization on NHANES 2021–2023 (n = 3,628).
### Pipeline Testing: 
Automated `pytest` unit tests verifying zero participant leakage (`SEQN` disjointness), strict exclusion of blood pressure measurements from model input features (zero target leakage), valid physiological/questionnaire value ranges, and proper handling of missingness.  
### Metrics: 
ROC-AUC, PR-AUC, F1-score, calibration plots, and subgroup fairness performance (sensitivity/specificity) across age, sex, and race/ethnicity strata.  
    
## Timeline:  
| Week | Date | Course Milestone | Team Deliverable |
| :--- | :--- | :--- | :--- |
| **Week 6** | Nov 25 | Project approval | Finalize `README.md`, verify 2017–2023 cohort counts (n = 8,299), add first summary table |
| **Week 7** | Dec 2 | Requirements due | Complete `requirements.md` in Kiro; freeze cohort, missingness, and feature definitions |
| **Week 8** | Dec 9 | Design spec due | Complete `design.md`; finalize merged analytic dataset and baseline descriptive Table 1 |
| **Week 9** | Dec 16 | EDA & task list | Complete EDA and `tasks.md`; run baseline and multivariable logistic regression |
| **Week 10** | Dec 23 | Tests & draft results | Train/tune XGBoost, run 2021–2023 temporal validation + SHAP + subgroup fairness, pass all `pytest` checks |
| **Week 11** | Dec 30 | Final submission | Code cleanup, reproducibility check, final report, and AI-use statement on Moodle |
| **Week 12** | Jan 6/13 | Presentations | Present findings and clinical interpretation |
