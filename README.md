# Mortgage Loan Approval Analysis and Prediction — Oregon, 2023

**Author:** Abdurrahman Assegaf  
**Focus:** Data Analysis · Binary Classification · Model Interpretation · Streamlit  
**Live application:** [Open the Streamlit app](https://pnilbb6bpsgpywly3zue2r.streamlit.app/)

## Overview

This project analyses 2023 Home Mortgage Disclosure Act (HMDA) applications for home-purchase loans in Oregon. It explores factors associated with loan denial, compares classification algorithms, and packages the selected model in a Streamlit application with separate EDA and prediction pages.

The model is intended as a **decision-support and prioritisation aid only**. It must not be used as an automated lending decision-maker.

## Dataset and Preparation

- **Source:** [HMDA Data Browser — FFIEC](https://ffiec.cfpb.gov/data-browser/)
- **Scope:** Oregon, 2023, home-purchase applications with action outcomes approved or denied.
- **Initial data:** 45,034 rows and 99 columns.
- **After duplicate removal:** 44,945 rows; 89 duplicate rows were removed.
- **Target:** `ditolak` (`1` = denied, `0` = approved); the denied class represents approximately 11.45% of the sample.
- **Train/test split:** 35,956 training rows and 8,989 test rows, using stratified sampling.

Leakage-prone fields such as `denial_reason-1`, `interest_rate`, and `purchaser_type` were excluded. Demographic columns were not used as model features.

## Methodology

1. Perform data cleaning and exploratory analysis.
2. Engineer features including `dti_numerik`, `loan_to_income`, `income_to_msa_median`, and `punya_coapplicant`.
3. Preprocess missing values and outliers, apply transformations, one-hot encoding, scaling, and feature selection.
4. Compare five classifiers using stratified five-fold cross-validation: Decision Tree, KNN, SVM, Random Forest, and HistGradientBoosting.
5. Tune the selected model with `RandomizedSearchCV`, select a decision threshold using out-of-fold predictions, and evaluate on the held-out test set.
6. Interpret model behaviour using permutation importance and review limitations, including subgroup-level differences.

## Test-Set Results

The selected HistGradientBoosting model was evaluated at a decision threshold of **0.329**:

| Metric | Result |
|---|---:|
| PR-AUC | 0.720 |
| ROC-AUC | 0.890 |
| Precision | 0.742 |
| Recall | 0.616 |
| F1-score | 0.673 |

The strongest permutation-importance signals included `dti_numerik`, `aus-1`, loan product type, and `property_value`. Metrics depend on the dataset, preprocessing, and selected threshold; they do not establish that the model is fair or suitable for real lending decisions.

## Streamlit Application

The application contains:

- **EDA page:** descriptive views of the HMDA Oregon dataset.
- **Prediction page:** prediction from form inputs or an uploaded CSV file.

To run locally:

```bash
python -m pip install -r deployment/requirements.txt
cd deployment/src
streamlit run streamlit_app.py
```

The deployment folder includes the model and preprocessing artifacts, default form values, and the cleaned dataset used by the EDA page.

## Repository Contents

- `mortgage_loan_approval_analysis.ipynb` — end-to-end EDA, feature engineering, modelling, evaluation, and model saving.
- `mortgage_model_inference.ipynb` — inference workflow using the saved model artifacts.
- `hmda_oregon_2023.csv` — source dataset used by the analysis.
- `model_ditolak.joblib` and `artefak_preprocessing.joblib` — saved model and preprocessing artifacts for notebook inference.
- `deployment/` — Streamlit application, requirements, model artifacts, and application data.

## Reproducibility

Run the analysis notebook from the project root so its relative dataset and artifact paths resolve correctly. Run the inference notebook after the model-training notebook has generated the `.joblib` files. For the deployed application, install the dependencies from `deployment/requirements.txt` and launch Streamlit from `deployment/src`.

## Limitations and Responsible Use

The dataset covers a specific geography, year, and subset of application outcomes. It does not include every factor a lender may consider, such as full credit history. The model may miss denials driven by unavailable information and may behave differently across population groups. Any real-world use would require legal, compliance, fairness, privacy, and human-review controls beyond this exploratory project.
