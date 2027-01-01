# Credit Default Risk Prediction & Explainable AI System

An end-to-end Machine Learning system for predicting serious customer delinquency risk, evaluating credit risk models, and generating explainable business insights.

## Project Overview

This project develops a machine learning-based credit risk assessment system using customer financial and credit history data.

It predicts the likelihood of a customer experiencing serious delinquency within the next two years.

The system includes:
- Data preprocessing and missing-value handling
- Imbalanced classification
- Logistic Regression and Random Forest
- Model comparison using validation data
- Classification threshold optimization
- Final evaluation on an independent test dataset
- SHAP-based model explainability
- Customer risk categorization
- Business insights and recommendations

## Business Problem

Financial institutions need to identify customers who may become seriously delinquent.

This system helps analyze customer risk probabilities and supports more informed credit risk assessment.

Model predictions should support human review, not automatically determine credit approval or rejection.

## Dataset

**Dataset:** Give Me Some Credit

- Total records: 150,000
- Features: 10
- Target: `SeriousDlqin2yrs`
- Target meaning: Serious delinquency within two years

The dataset contains customer credit history and financial information.

Note: The dataset CSV is not included in this repository. Place `cs-training.csv` inside the `data/` folder before running the project.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SHAP
- Joblib

## Machine Learning Workflow

1. Load the dataset.
2. Remove unnecessary columns.
3. Split data into training, validation, and test sets.
4. Handle missing values using median imputation.
5. Train Logistic Regression and Random Forest.
6. Compare models using validation metrics.
7. Optimize the classification threshold using validation data.
8. Evaluate the selected model on independent test data.
9. Generate SHAP explanations.
10. Perform customer risk analysis.
11. Generate business insights.

## Dataset Split

| Dataset | Records | Purpose |
|---|---:|---|
| Training | 90,000 | Model training |
| Validation | 30,000 | Model comparison and threshold tuning |
| Testing | 30,000 | Final model evaluation |

## Validation Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7951 | 0.1873 | 0.6190 | 0.2876 | 0.7851 | 0.2942 |
| Random Forest | 0.8309 | 0.2391 | 0.7012 | 0.3566 | 0.8589 | 0.3676 |

**Selected Model:** Random Forest

Random Forest achieved stronger validation ROC-AUC, PR-AUC, Recall, and F1 Score.

## Threshold Optimization

The classification threshold was tuned using validation data.

**Selected validation threshold: 0.70**

| Metric | Score |
|---|---:|
| Precision | 0.3780 |
| Recall | 0.4758 |
| F1 Score | 0.4213 |

The selected threshold was then used for final test evaluation.

## Final Test Evaluation

**Model:** Random Forest  
**Threshold:** 0.70

| Metric | Score |
|---|---:|
| Precision | 0.3832 |
| Recall | 0.4893 |
| F1 Score | 0.4298 |
| ROC-AUC | 0.8635 |
| PR-AUC | 0.3783 |

The final evaluation was performed on a held-out test dataset.

Because the dataset is imbalanced, precision, recall, F1 Score, and PR-AUC are important alongside accuracy.

## Explainable AI – SHAP

SHAP (SHapley Additive exPlanations) is used to understand how customer features influence model predictions.

The SHAP summary plot provides an overview of feature contributions to model predictions.

![SHAP Summary](images/shap_summary.png)

## Model Evaluation Visualizations

### Logistic Regression – Validation Confusion Matrix

![Logistic Regression Confusion Matrix](images/logistic_regression_validation_confusion_matrix.png)

### Random Forest – Validation Confusion Matrix

![Random Forest Confusion Matrix](images/random_forest_validation_confusion_matrix.png)

### Threshold Analysis

![Threshold Analysis](images/threshold_analysis.png)

### Final Test Confusion Matrix

![Final Test Confusion Matrix](images/final_test_confusion_matrix.png)

## Customer Risk Analysis

Customers are categorized using probability-based heuristic risk bands:

- Low Risk: Probability below 0.30
- Medium Risk: Probability from 0.30 to below 0.70
- High Risk: Probability of 0.70 or higher

Risk category distribution on the test dataset:

| Risk Category | Customers |
|---|---:|
| Low Risk | 18,932 |
| Medium Risk | 8,508 |
| High Risk | 2,560 |

These are analytical risk bands, not independently validated lending policy thresholds.

## Business Insights

The system generates recommendations such as:

1. Review high-risk cases for additional assessment.
2. Monitor medium-risk customers regularly.
3. Maintain routine monitoring for low-risk customers.
4. Validate model predictions before making credit decisions.

## Project Structure

```text
credit-default-risk-xai/
│
├── data/
│   └── cs-training.csv
│
├── src/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   ├── threshold_tuning.py
│   ├── final_evaluation.py
│   ├── explain.py
│   ├── risk_analysis.py
│   └── business_insights.py
│
├── reports/
│   ├── models/
│   ├── Model_Evaluation_Report.csv
│   ├── Threshold_Tuning_Report.csv
│   ├── Final_Test_Evaluation.csv
│   ├── Customer_Risk_Analysis.csv
│   └── Business_Insights_Report.txt
│
├── images/
│   ├── shap_summary.png
│   ├── logistic_regression_validation_confusion_matrix.png
│   ├── random_forest_validation_confusion_matrix.png
│   ├── threshold_analysis.png
│   └── final_test_confusion_matrix.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/parv-dabhi/credit-default-risk-xai.git
cd credit-default-risk-xai
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Add Dataset

Place `cs-training.csv` inside the `data/` folder.

### 6. Run the Project

Run these commands in order:

```bash
python src/load_data.py
python src/train.py
python src/evaluate.py
python src/threshold_tuning.py
python src/final_evaluation.py
python src/explain.py
python src/risk_analysis.py
python src/business_insights.py
```

## Key Learning Outcomes

- Imbalanced classification
- Train-validation-test methodology
- Model comparison and evaluation
- Precision-recall trade-offs
- Classification threshold optimization
- Explainable Machine Learning using SHAP
- Risk segmentation
- Business-oriented model interpretation

## Limitations

- Model performance depends on the available historical dataset.
- Risk categories are heuristic and require business validation.
- Model outputs should not be used as the sole basis for lending decisions.
- Fairness, bias, and real-world deployment validation require further investigation.

## Author

**Parv Dabhi**

AI/ML & Generative AI Engineering Portfolio

---

**Project Status:** Machine Learning pipeline and evaluation completed.
