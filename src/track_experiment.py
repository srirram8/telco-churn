import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("telco-churn-tp03")

with mlflow.start_run(run_name="first-test-run"):
    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("stage", "TP03")

    mlflow.log_metric("test_score", 0.80)

    print("Experiment created successfully!")
    print("Run ID:", mlflow.active_run().info.run_id)
