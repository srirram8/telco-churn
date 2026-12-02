# =========================================
# TELCO CUSTOMER CHURN PROJECT
# STEP 3: LOAD DATASET
# =========================================

import os

import pandas as pd

# Dataset path
file_path = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Check whether file exists
if os.path.exists(file_path):
    # Load dataset
    df = pd.read_csv(file_path)

    print("Dataset loaded successfully!")

    # Display first 5 rows
    print("\nFirst 5 rows:")
    print(df.head())

    # Dataset dimensions
    print("\nDataset shape:")
    print(df.shape)

    # Column names
    print("\nDataset columns:")
    print(df.columns.tolist())

else:
    print("ERROR: Dataset file not found!")
    print("Please check the CSV file location.")
