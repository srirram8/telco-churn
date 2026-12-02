from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE = BASE_DIR / "data" / "raw" / "telco.csv"
OUTPUT = BASE_DIR / "data" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)


def prepare_data():

    df = pd.read_csv(SOURCE)

    # Convert TotalCharges
    df["TotalCharges"] = df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="raise")

    # Target
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Remove ID and target from features
    X = df.drop(columns=["customerID", "Churn"])

    # 60% training, 40% remaining
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=42
    )

    # 20% validation, 20% test
    X_valid, X_test, y_valid, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    datasets = {
        "X_train": X_train,
        "X_valid": X_valid,
        "X_test": X_test,
        "y_train": y_train,
        "y_valid": y_valid,
        "y_test": y_test,
    }

    for name, data in datasets.items():
        data.to_csv(OUTPUT / f"{name}.csv", index=False)

    print("Data preparation completed!")
    print("Training:", len(X_train))
    print("Validation:", len(X_valid))
    print("Test:", len(X_test))


if __name__ == "__main__":
    prepare_data()
