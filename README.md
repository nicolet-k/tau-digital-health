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

## Literature Background

### Paper 1 (Same Data)
**Study:** *Shapely additive values can effectively visualize pertinent covariates in machine learning when predicting hypertension* ([PMC10710553](https://pmc.ncbi.nlm.nih.gov/articles/PMC10710553/))

| Dimension | Summary |
| :--- | :--- |
| **What they did** | Built an `XGBoost` model on NHANES data to predict hypertension (BP ≥ 130/80 mmHg) using nutritional and demographic covariates, paired with `SHAP` values for model transparency. |
| **What they found** | Nutritional covariates (sodium, caffeine, potassium, alcohol, calories) contributed 37% and demographic factors contributed 63% to overall model predictions. |
| **What they left open** | Predicted *overall* hypertension (including already-diagnosed patients) rather than isolating *undiagnosed* cases, did not incorporate routine metabolic lab biomarkers, and did not test temporal generalization across post-2020 NHANES cycles. |

### Paper 2 (Similar Question)
**Study:** Ihenetu et al., *Journal of Medical Internet Research* (2026) — *Evaluation of a National Health Service Machine-Learning Model for Hypertension Case-Finding: Retrospective Cohort Study* ([PMC13577441](https://pmc.ncbi.nlm.nih.gov/articles/PMC13577441/))

| Dimension | Summary |
| :--- | :--- |
| **What they did** | Evaluated a deployed UK NHS machine-learning model designed to identify adults at risk of undiagnosed hypertension across ~1.8M primary-care patients using sociodemographic and census variables, comparing it against logistic regression and auditing performance across demographic subgroups. |
| **What they found** | Model performance was comparable to a more interpretable logistic regression baseline, and predictions showed strong age disparities (96.2% predicted positive in ages 70–79 vs. 0.08% in ages 20–39), highlighting the need for subgroup fairness checks in hypertension screening. |
| **What they left open** | Relied only on sociodemographic and census features without dietary intake or routine metabolic lab biomarkers, lacked standardized blood pressure examination ground truth across all adults, and did not include `SHAP` feature-level explainability. |

### The Gap Our Project Fills
Existing NHANES machine learning studies predict *all* hypertension (mixing diagnosed and undiagnosed individuals), while real-world ML case-finding models for undiagnosed hypertension rely primarily on sociodemographic variables and struggle with age-group disparities. Our project builds and evaluates a leakage-free, explainable binary classifier (`XGBoost` + `SHAP`) specifically for **undiagnosed hypertension** on recent NHANES data (2017–2023), testing whether adding routine dietary and metabolic laboratory markers improves upon a logistic regression baseline under temporal validation and a subgroup fairness audit.
  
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
