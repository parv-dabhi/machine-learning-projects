
import joblib
import pandas as pd
from pathlib import Path

from load_data import load_dataset
from preprocess import preprocess_data


def analyze_customer_risk():

    df = load_dataset()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        imputer
    ) = preprocess_data(df)

    project_dir = Path(__file__).resolve().parent.parent

    model_path = project_dir / "reports" / "models" / "random_forest.pkl"
    threshold_path = project_dir / "reports" / "best_threshold.pkl"

    model = joblib.load(model_path)
    threshold = joblib.load(threshold_path)

    probabilities = model.predict_proba(X_test)[:, 1]

    risk_report = pd.DataFrame({
        "Record_ID": X_test.index,
        "Risk_Probability": probabilities,
        "Actual_Delinquency": y_test.values
    })

    risk_report["Risk_Category"] = pd.cut(
        risk_report["Risk_Probability"],
        bins=[-1, 0.30, threshold, 1.0],
        labels=["Low Risk", "Medium Risk", "High Risk"],
        include_lowest=True
    )

    report_dir = project_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    report_path = report_dir / "Customer_Risk_Analysis.csv"
    risk_report.to_csv(report_path, index=False)

    print("\nCustomer Risk Analysis Completed!")

    print("\nRisk Category Distribution:")
    print(risk_report["Risk_Category"].value_counts())

    print("\nReport saved at:", report_path)


if __name__ == "__main__":
    analyze_customer_risk()
