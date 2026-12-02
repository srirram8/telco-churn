from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn

# Load existing TP02 model
model = joblib.load("models/churn_model.pkl")

# Configure MLflow
mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("telco-churn-tp03")

# Track experiment
with mlflow.start_run():
    mlflow.log_param("model", "Telco Churn")
    mlflow.log_param("stage", "TP03")

    mlflow.sklearn.log_model(
        model, artifact_path="model", serialization_format="cloudpickle"
    )

    for filename in ["reports/metadata.json", "reports/model_comparison.csv"]:
        if Path(filename).exists():
            mlflow.log_artifact(filename)

print("TP03 COMPLETED SUCCESSFULLY")
