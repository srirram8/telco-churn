import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# 1. Load dataset
file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Clean numeric columns
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].replace(r"^\s*$", pd.NA, regex=True), errors="raise"
)

df["tenure"] = pd.to_numeric(df["tenure"], errors="raise")
df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="raise")

# 3. Define target
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# 4. Split data: 60% training, 20% validation, 20% test
train_df, remaining_df = train_test_split(
    df, test_size=0.4, stratify=df["Churn"], random_state=42
)

valid_df, test_df = train_test_split(
    remaining_df, test_size=0.5, stratify=remaining_df["Churn"], random_state=42
)

print("\nDataset splits:")
print("Training:", train_df.shape)
print("Validation:", valid_df.shape)
print("Test:", test_df.shape)

# 5. Select first two features
features = ["tenure", "MonthlyCharges"]

X_train = train_df[features]
y_train = train_df["Churn"]

X_valid = valid_df[features]
y_valid = valid_df["Churn"]

# 6. Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 7. Validation predictions
y_pred = model.predict(X_valid)

print("\n===== LOGISTIC REGRESSION =====")
print("Accuracy:", accuracy_score(y_valid, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_valid, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(classification_report(y_valid, y_pred, zero_division=0))

# 8. Majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_valid)

print("\n===== MAJORITY CLASS BASELINE =====")
print("Accuracy:", accuracy_score(y_valid, baseline_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_valid, baseline_pred, labels=[0, 1]))

print("\nPositive class: Churn = Yes (1)")
print("Confusion matrix labels: [0 = No churn, 1 = Churn]")
print("\nSTEP 1 COMPLETED!")
