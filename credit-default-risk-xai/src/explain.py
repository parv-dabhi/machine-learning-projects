
import joblib
import shap
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

from load_data import load_dataset
from preprocess import preprocess_data


def explain_model():

    df = load_dataset()

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        imputer
    ) = preprocess_data(df)

    project_dir = Path(__file__).resolve().parent.parent

    model_path = project_dir / "reports" / "models" / "random_forest.pkl"
    model = joblib.load(model_path)

    # Explain a representative training sample
    X_sample = X_train.sample(n=500, random_state=42)

    print("Calculating SHAP values...")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    elif len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    image_dir = project_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    shap.summary_plot(
        shap_values,
        X_sample,
        show=False
    )

    plt.title("Credit Delinquency Risk - SHAP Summary")
    plt.tight_layout()

    plt.savefig(
        image_dir / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("SHAP explanation completed!")
    print("SHAP plot saved successfully!")


if __name__ == "__main__":
    explain_model()
