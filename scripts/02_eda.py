import os

import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/telco_churn_cleaned.csv")

print("DATASET INFORMATION")
print("===================")

# Dataset shape
print("\nDataset shape:")
print(df.shape)

# First five rows
print("\nFirst five rows:")
print(df.head())

# Data types
print("\nColumn data types:")
print(df.dtypes)

# Statistical summary
print("\nStatistical summary:")
print(df.describe())

# Missing values
print("\nMissing values:")
print(df.isnull().sum())

# Churn distribution
print("\nChurn distribution:")
print(df["Churn"].value_counts())

# Churn percentage
print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Save EDA report
os.makedirs("reports", exist_ok=True)

with open("reports/eda_summary.txt", "w") as f:
    f.write("TELCO CUSTOMER CHURN EDA REPORT\n")
    f.write(str(df.describe()))
    f.write("\n\nChurn Distribution:\n")
    f.write(str(df["Churn"].value_counts()))
    f.write("\n\nMissing Values:\n")
    f.write(str(df.isnull().sum()))

print("\nEDA analysis completed successfully!")
print("Report saved in reports/eda_summary.txt")
