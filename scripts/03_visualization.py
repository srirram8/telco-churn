import os

import matplotlib.pyplot as plt
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/telco_churn_cleaned.csv")

# Create folder for charts
os.makedirs("reports/figures", exist_ok=True)

# 1. Customer churn distribution
df["Churn"].value_counts().plot(kind="bar", title="Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig("reports/figures/churn_distribution.png")
plt.show()
plt.close()

# 2. Churn by contract type
pd.crosstab(df["Contract"], df["Churn"], normalize="index").plot(
    kind="bar", stacked=True, title="Churn by Contract Type"
)

plt.ylabel("Proportion of Customers")
plt.tight_layout()
plt.savefig("reports/figures/churn_by_contract.png")
plt.show()
plt.close()

# 3. Churn by gender
pd.crosstab(df["gender"], df["Churn"], normalize="index").plot(
    kind="bar", stacked=True, title="Churn by Gender"
)

plt.ylabel("Proportion of Customers")
plt.tight_layout()
plt.savefig("reports/figures/churn_by_gender.png")
plt.show()
plt.close()

# 4. Monthly charges by churn
df.boxplot(column="MonthlyCharges", by="Churn")
plt.title("Monthly Charges by Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.savefig("reports/figures/monthly_charges.png")
plt.show()
plt.close()

# 5. Tenure by churn
df.boxplot(column="tenure", by="Churn")
plt.title("Customer Tenure by Churn")
plt.suptitle("")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.savefig("reports/figures/tenure_by_churn.png")
plt.show()
plt.close()

print("All visualizations created successfully!")
print("Charts saved in reports/figures/")
