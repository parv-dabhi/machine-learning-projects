
import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

from load_data import load_dataset
from preprocess import preprocess_data


def tune_threshold():

    df = load_dataset()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        imputer
    ) = preprocess_data(df)

    project_dir = Path(__file__).resolve().parent.parent
    model_path = project_dir / "reports" / "models" / "random_forest.pkl"

    model = joblib.load(model_path)

    # Use validation data only for threshold selection
    probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.10, 0.91, 0.05)
    results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        results.append({
            "Threshold": round(threshold, 2),
            "Precision": precision,
            "Recall": recall,
            "F1_Score": f1
        })

    results_df = pd.DataFrame(results)

    report_dir = project_dir / "reports"
    image_dir = project_dir / "images"

    results_df.to_csv(
        report_dir / "Threshold_Tuning_Report.csv",
        index=False
    )

    plt.figure(figsize=(9, 6))

    plt.plot(
        results_df["Threshold"],
        results_df["Precision"],
        marker="o",
        label="Precision"
    )

    plt.plot(
        results_df["Threshold"],
        results_df["Recall"],
        marker="o",
        label="Recall"
    )

    plt.plot(
        results_df["Threshold"],
        results_df["F1_Score"],
        marker="o",
        label="F1 Score"
    )

    plt.xlabel("Classification Threshold")
    plt.ylabel("Score")
    plt.title("Random Forest Validation Threshold Analysis")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        image_dir / "threshold_analysis.png",
        dpi=300
    )

    plt.close()

    best_row = results_df.loc[results_df["F1_Score"].idxmax()]

    print("\nValidation Threshold Results:")
    print(results_df.round(4).to_string(index=False))

    print("\nBest Validation Threshold:")
    print(best_row)

    # Save selected threshold for final test evaluation
    joblib.dump(
        float(best_row["Threshold"]),
        report_dir / "best_threshold.pkl"
    )

    print("\nBest threshold saved successfully!")


if __name__ == "__main__":
    tune_threshold()
