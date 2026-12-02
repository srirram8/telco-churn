import json
from pathlib import Path
from time import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Load data
df = pd.read_csv("data/processed/telco_churn_cleaned.csv")

X = df.drop(columns=["Churn"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Split data
X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

numeric = X.select_dtypes(include="number").columns
categorical = X.select_dtypes(exclude="number").columns

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Baseline": DummyClassifier(strategy="most_frequent"),
}

results = []
best_score = -1
best_model = None

for name, classifier in models.items():
    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            ),
        ]
    )

    model = Pipeline([("preprocessor", preprocessor), ("classifier", classifier)])

    start = time()
    model.fit(X_train, y_train)
    predictions = model.predict(X_valid)

    results.append(
        {
            "model": name,
            "accuracy": accuracy_score(y_valid, predictions),
            "precision": precision_score(y_valid, predictions, zero_division=0),
            "recall": recall_score(y_valid, predictions, zero_division=0),
            "f1": f1_score(y_valid, predictions, zero_division=0),
            "fit_seconds": round(time() - start, 2),
        }
    )

    if name != "Baseline" and results[-1]["f1"] > best_score:
        best_score = results[-1]["f1"]
        best_model = model

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

pd.DataFrame(results).to_csv("reports/model_comparison.csv", index=False)

joblib.dump(best_model, "models/churn_model.pkl")

with open("reports/metadata.json", "w") as f:
    json.dump(
        {
            "random_state": 42,
            "selected_model": str(best_model),
            "features": list(X.columns),
        },
        f,
        indent=4,
    )

print(pd.DataFrame(results).to_string(index=False))
print("\nTP02 TRAINING COMPLETED!")

# TP03 MLflow tracking
import joblib
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("telco-churn-tp03")

best_model = joblib.load("models/churn_model.pkl")

with mlflow.start_run(run_name="logistic-regression"):
    mlflow.log_param("model_type", "Logistic Regression")
    mlflow.log_param("random_state", 42)

    mlflow.sklearn.log_model(best_model, name="churn_pipeline")

    print("TP03 MLflow tracking completed!")
