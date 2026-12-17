import pandas as pd
import numpy as np

# 1. Load the dataset directly from the UCI repository
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

# The raw file has no header row, so we assign clear column names
columns = [
    "checking_status", "duration_months", "credit_history", "purpose",
    "credit_amount", "savings_status", "employment_since", "installment_rate",
    "personal_status_sex", "other_debtors", "residence_since", "property",
    "age", "other_installment_plans", "housing", "existing_credits",
    "job", "num_dependents", "telephone", "foreign_worker", "target_raw"
]

df = pd.read_csv(url, sep=" ", names=columns)

# 2. Define the Target (What we are trying to predict)
# In the raw UCI dataset: 1 = Good borrower, 2 = Bad borrower (Default)
# In banking risk, we always set: 1 = Default (Bad), 0 = Non-Default (Good)
df["default"] = (df["target_raw"] == 2).astype(int)
df = df.drop(columns=["target_raw"])

# 3. Inspect basic numbers
total_rows = len(df)
total_defaults = df["default"].sum()
default_rate = df["default"].mean() * 100

print(f"Total Loan Applications: {total_rows}")
print(f"Total Defaults (Bad):    {total_defaults}")
print(f"Overall Default Rate:    {default_rate:.2f}%\n")

# 4. Train / Test Split (Written from scratch, no sklearn)
# Why split? If we test our model on the exact same borrowers it studied from,
# it's like giving a student the exact exam paper beforehand.
# We hold back 20% (200 loans) to test how well our model predicts unseen borrowers.
np.random.seed(42)  # Fixes randomness so we get the exact same split every run
shuffled_indices = np.random.permutation(total_rows)

test_size = int(0.2 * total_rows)
test_indices = shuffled_indices[:test_size]
train_indices = shuffled_indices[test_size:]

train_df = df.iloc[train_indices].reset_index(drop=True)
test_df = df.iloc[test_indices].reset_index(drop=True)

print(f"Training Set: {len(train_df)} rows | Default Rate: {train_df['default'].mean()*100:.2f}%")
print(f"Testing Set:  {len(test_df)} rows | Default Rate: {test_df['default'].mean()*100:.2f}%")

# 5. Save clean train and test files locally so we never depend on the internet later
train_df.to_csv("train.csv", index=False)
test_df.to_csv("test.csv", index=False)
print("\nSaved train.csv and test.csv successfully.")