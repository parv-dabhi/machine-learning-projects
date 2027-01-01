
import joblib
from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report
)

from load_data import load_dataset
from preprocess import preprocess_data


def train_models():

    df = load_dataset()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        imputer
    ) = preprocess_data(df)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    results = []

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = model.predict(X_val)

        roc_auc = roc_auc_score(y_val, probabilities)
        pr_auc = average_precision_score(y_val, probabilities)

        results.append({
            "Model": name,
            "ROC_AUC": roc_auc,
            "PR_AUC": pr_auc
        })

        print("\nValidation Results:")
        print("ROC-AUC:", round(roc_auc, 4))
        print("PR-AUC:", round(pr_auc, 4))
        print(classification_report(y_val, predictions))

        project_dir = Path(__file__).resolve().parent.parent
        model_dir = project_dir / "reports" / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(model, model_dir / f"{name}.pkl")

    joblib.dump(imputer, model_dir / "median_imputer.pkl")

    print("\nValidation Model Comparison:")
    for result in results:
        print(result)

    print("\nModels trained and saved successfully!")


if __name__ == "__main__":
    train_models()
