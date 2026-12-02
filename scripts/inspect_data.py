import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "telco.csv"
REPORT = ROOT / "reports" / "data_overview.json"


def inspect_data():

    if not SOURCE.exists():
        raise FileNotFoundError(f"Dataset not found: {SOURCE}")

    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()

    df = pd.read_csv(SOURCE)

    missing = df.isna().sum()

    whitespace = df.astype("string").apply(lambda col: col.str.strip().eq("").sum())

    counts = df["Churn"].value_counts(dropna=False)
    proportions = df["Churn"].value_counts(normalize=True, dropna=False)

    duplicate_ids = int(df["customerID"].duplicated().sum())

    report = {
        "source": str(SOURCE.relative_to(ROOT)),
        "sha256": source_hash,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "churn_counts": {str(k): int(v) for k, v in counts.items()},
        "churn_proportions": {str(k): float(v) for k, v in proportions.items()},
        "duplicate_customer_ids": duplicate_ids,
        "missing_values": {col: int(v) for col, v in missing.items()},
        "empty_or_whitespace_values": {col: int(v) for col, v in whitespace.items()},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "pandas": version("pandas"),
        },
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)

    REPORT.write_text(json.dumps(report, indent=4), encoding="utf-8")

    print("Inspection completed!")
    print("Dataset shape:", df.shape)
    print("Duplicate IDs:", duplicate_ids)
    print("Report saved to:", REPORT)


if __name__ == "__main__":
    inspect_data()
