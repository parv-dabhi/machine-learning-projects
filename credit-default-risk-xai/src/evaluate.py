
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from load_data import load_dataset
from preprocess import preprocess_data


def evaluate_models():

    df = load_dataset()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        imputer
    ) = preprocess_data(df)

    project_dir = Path(__file__).resolve().parent.parent
    model_dir = project_dir / "reports" / "models"
    image_dir = project_dir / "images"

    model_names = [
        "logistic_regression",
        "random_forest"
    ]

    results = []

    for name in model_names:

        model_path = model_dir / f"{name}.pkl"
        model = joblib.load(model_path)

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_val, predictions),
            "Precision": precision_score(y_val, predictions, zero_division=0),
            "Recall": recall_score(y_val, predictions, zero_division=0),
            "F1_Score": f1_score(y_val, predictions, zero_division=0),
            "ROC_AUC": roc_auc_score(y_val, probabilities),
            "PR_AUC": average_precision_score(y_val, probabilities)
        }

        results.append(metrics)

        cm = confusion_matrix(y_val, predictions)

        plt.figure(figsize=(7, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["No Delinquency", "Delinquency"],
            yticklabels=["No Delinquency", "Delinquency"]
        )

        plt.title(f"{name} - Validation Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()

        plt.savefig(
            image_dir / f"{name}_validation_confusion_matrix.png",
            dpi=300
        )

        plt.close()

    results_df = pd.DataFrame(results)

    report_dir = project_dir / "reports"
    results_df.to_csv(
        report_dir / "Model_Evaluation_Report.csv",
        index=False
    )

    print("\nVALIDATION MODEL EVALUATION")
    print(results_df.round(4).to_string(index=False))

    print("\nValidation evaluation report saved successfully!")


if __name__ == "__main__":
    evaluate_models()
