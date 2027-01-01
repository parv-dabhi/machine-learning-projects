
from pathlib import Path
import pandas as pd


def load_dataset():
    project_dir = Path(__file__).resolve().parent.parent
    file_path = project_dir / "data" / "cs-training.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    # Remove unnecessary index column
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    print("Dataset loaded successfully!")
    print("Dataset Shape:", df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nMissing Values:")
    print(df.isnull().sum())

    return df


if __name__ == "__main__":
    load_dataset()
