import os

import pandas as pd

# Load original dataset
file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(file_path)

print("Original shape:", df.shape)

# Check duplicates
print("Duplicate rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Remove missing TotalCharges
df = df.dropna(subset=["TotalCharges"])

# Remove customer ID
df = df.drop(columns=["customerID"])

# Save cleaned data
os.makedirs("data/processed", exist_ok=True)

df.to_csv("data/processed/telco_churn_cleaned.csv", index=False)

print("\nCleaning completed!")
print("Cleaned shape:", df.shape)
print("Saved successfully!")
