
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


def preprocess_data(df):

    X = df.drop(columns=["SeriousDlqin2yrs"])
    y = df["SeriousDlqin2yrs"]

    # First split: 80% development, 20% final test
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Second split: divide development into 60% train and 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=42,
        stratify=y_dev
    )

    # Fit imputer only on training data
    imputer = SimpleImputer(strategy="median")

    X_train = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X.columns,
        index=X_train.index
    )

    X_val = pd.DataFrame(
        imputer.transform(X_val),
        columns=X.columns,
        index=X_val.index
    )

    X_test = pd.DataFrame(
        imputer.transform(X_test),
        columns=X.columns,
        index=X_test.index
    )

    print("Preprocessing completed successfully!")
    print("Training Features:", X_train.shape)
    print("Validation Features:", X_val.shape)
    print("Testing Features:", X_test.shape)

    print("Training Missing Values:", X_train.isnull().sum().sum())
    print("Validation Missing Values:", X_val.isnull().sum().sum())
    print("Testing Missing Values:", X_test.isnull().sum().sum())

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        imputer
    )


if __name__ == "__main__":
    from load_data import load_dataset

    df = load_dataset()
    preprocess_data(df)
