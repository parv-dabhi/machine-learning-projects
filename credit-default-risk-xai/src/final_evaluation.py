
import joblib
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from load_data import load_dataset
from preprocess import preprocess_data


def final_evaluation():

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

    # Final evaluation on untouched test data
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "Model": "Random Forest",
        "Threshold": threshold,
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1_Score": f1_score(y_test, predictions),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
        "PR_AUC": average_precision_score(y_test, probabilities)
    }

    print("\nFINAL TEST EVALUATION")
    print(pd.Series(metrics).to_string())

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    report_dir = project_dir / "reports"
    image_dir = project_dir / "images"

    pd.DataFrame([metrics]).to_csv(
        report_dir / "Final_Test_Evaluation.csv",
        index=False
    )

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Delinquency", "Delinquency"],
        yticklabels=["No Delinquency", "Delinquency"]
    )

    plt.title("Random Forest - Final Test Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    plt.savefig(
        image_dir / "final_test_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nFinal test report and confusion matrix saved successfully!")


if __name__ == "__main__":
    final_evaluation()
