"""
ISM2411 Capstone — Accounts Payable Ledger Analysis
Author: Michael Amada
Date:   12/4/2026

Module 13 Data Inspection Observations (Raw Shape: 5,000 rows x 8 columns):
  1. Column names contain spaces and capital letters (need snake_case).
  2. Invoice Date has 29 missing values and potential malformed text dates (e.g., TBD).
  3. Department has 103 missing values (NaN); Days To Pay has 96 missing values.
  4. Amount is stored as string text with '$' and ',' (e.g., "$16,491.80"), including negative credit memos.
  5. Expense Category has inconsistent casing, extra whitespace, and two misspellings:
     - "office suplies" (38 rows) -> "Office Supplies"
     - "Sofware" (25 rows) -> "Software"
  6. Days To Pay contains impossible placeholder values of 9999.0 in .describe().
  7. Exact duplicate invoice rows exist (invoice numbers span 20001-24960 across 5,000 rows).

Business Questions:
  1. Which departments and expense categories drive the highest total net spend across 2025?
  2. How do average days to pay and late-invoice rates compare across Net 15, Net 30, and Net 60 payment terms?
  3. Are there seasonal spikes or dips in accounts payable spending across months in 2025?

AI Disclosure: I used ai to help me understand the errors and inconsistencies in the raw data.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# Ensure output directories exist
os.makedirs("charts", exist_ok=True)
os.makedirs("data", exist_ok=True)

# 1. LOAD 
DATA_FILE = "data/capstone_accounting.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)

# 2. CLEAN
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

df["invoice_date"] = pd.to_datetime(df["invoice_date"], format="mixed", errors="coerce")
df = df.dropna(subset=["invoice_date"])

df["amount"] = (
    df["amount"]
    .astype(str)
    .str.replace("$", "", regex=False)
    .str.replace(",", "", regex=False)
    .astype(float)
)

df["expense_category"] = df["expense_category"].astype(str).str.strip().str.title()
df["expense_category"] = df["expense_category"].replace({
    "Office Suplies": "Office Supplies",
    "Sofware": "Software"
})

df["department"] = df["department"].str.strip().fillna("Unknown")

df = df.drop_duplicates()

df["days_to_pay"] = pd.to_numeric(df["days_to_pay"], errors="coerce").replace(9999, pd.NA)
df["days_to_pay"] = df["days_to_pay"].fillna(df["days_to_pay"].median())

print("Clean shape:", df.shape)

# 3. DERIVED COLUMNS
df["month"] = df["invoice_date"].dt.month
df["quarter"] = df["invoice_date"].dt.quarter
df["allowed_days"] = df["payment_terms"].str.strip().str.replace("Net ", "", regex=False).astype(int)
df["is_late"] = df["days_to_pay"] > df["allowed_days"]

# 4. DESCRIPTIVE SUMMARY
print("\nDescriptive stats (clean):")
print(df.describe())

# 5. BUSINESS QUESTION 1
# Which departments and expense categories drive the highest total net spend across 2025?
dept_spend = df.groupby("department")["amount"].sum().sort_values(ascending=False)
print("\nTotal net spend by department:")
print(dept_spend)

cat_spend = df.groupby("expense_category")["amount"].sum().sort_values(ascending=True)
print("\nNet spend by expense category:")
print(cat_spend)

plt.figure(figsize=(9, 5))
cat_spend.plot(kind="barh", color="#2b5c8f")
plt.title("2025 Total Net Spend by Expense Category")
plt.xlabel("Net Spend ($)")
plt.ylabel("Expense Category")
plt.tight_layout()
plt.savefig("charts/q1_spend_by_category.png", dpi=150)
plt.close()
# Finding: Information Technology ($4,816,718.72) and Marketing ($3,800,676.44) were the highest-spending departments, while Software ($5,929,225.35) and Consulting ($5,214,608.78) drove the largest share of expense category spend across 2025.

# 6. BUSINESS QUESTION 2
# How do average days to pay and late-invoice rates compare across Net 15, Net 30, and Net 60 payment terms?
terms_summary = df.groupby("payment_terms").agg(
    avg_days_to_pay=("days_to_pay", "mean"),
    late_rate_pct=("is_late", lambda x: x.mean() * 100)
)
print("\nPayment speed and late rate by payment terms:")
print(terms_summary)

plt.figure(figsize=(8, 5))
terms_summary["late_rate_pct"].plot(kind="bar", color="#c95b3c")
plt.title("Late Invoice Rate (%) by Payment Terms")
plt.xlabel("Payment Terms")
plt.ylabel("Late Invoices (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/q2_late_rate_by_terms.png", dpi=150)
plt.close()
# Finding: Net 15 invoices had the highest late-payment rate at 51.6% (averaging 19.5 days to pay), compared to 27.7% for Net 30 (28.1 days) and 25.0% for Net 60 (57.1 days), showing that shorter payment windows are missed nearly twice as often.

# 7. BUSINESS QUESTION 3
# Are there seasonal spikes or dips in accounts payable spending across months in 2025?
monthly_spend = df.groupby("month")["amount"].sum()
print("\nMonthly net spend across 2025:")
print(monthly_spend)

plt.figure(figsize=(9, 5))
monthly_spend.plot(kind="line", marker="o", color="#2b5c8f")
plt.title("2025 Monthly Accounts Payable Net Spend")
plt.xlabel("Month (1 = Jan, 12 = Dec)")
plt.ylabel("Net Spend ($)")
plt.xticks(range(1, 13))
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("charts/q3_monthly_spend.png", dpi=150)
plt.close()
# Finding: Monthly accounts payable net spend spiked sharply at the start and end of the year—peaking in January ($2,823,170.44) and December ($2,392,072.52)—while dipping to its lowest point in July ($1,227,358.14).

# 8. SAVE CLEAN DATA
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")