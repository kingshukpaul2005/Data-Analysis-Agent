"""
ground_truth.py - compute known answers locally, WITHOUT the agent or any LLM.

Run:
    python ground_truth.py data\\Student_Depression_Dataset.csv

Step 1 prints the data profile (types, category values, missing values) so you
can write questions that use real values. Step 2 computes answers.

Do not trust this script blindly either: check at least two answers with an
Excel pivot table. Two independent methods agreeing is your verification.
"""

import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/Student_Depression_Dataset.csv"
df = pd.read_csv(path)
pd.set_option("display.width", 120)

print("=== 1. PROFILE ===")
print("shape:", df.shape)
print("\ndtypes:\n", df.dtypes)
print("\nmissing values per column:\n", df.isna().sum())
for col in df.select_dtypes(exclude="number").columns:
    print(f"\n{col} values:\n{df[col].value_counts(dropna=False).to_string()}")
print("\nnumeric summary:\n", df.describe().T)

for col in ("Cost_without_study", "CGPA", "Age"):
    if col in df and not pd.api.types.is_numeric_dtype(df[col]):
        print(f"\nWARNING: {col} is not numeric - questions about its sum/mean need care.")


def show(label, value):
    print(f"\n[{label}]\n{value}")


print("\n=== 2. YOUR THREE QUESTIONS ===")
show("Q1 sum of Cost_without_study in Dhaka",
     df.loc[df["Home_division"] == "Dhaka", "Cost_without_study"].sum())

spend = df.groupby("Home_division")["Cost_without_study"].mean().sort_values(ascending=False)
show("Q2 mean Cost_without_study by division (top = answer; check the gap to 2nd place)",
     spend.round(2))

cgpa_mean = df.groupby("Home_division")["CGPA"].mean().sort_values()
cgpa_min = df.groupby("Home_division")["CGPA"].min().sort_values()
show("Q3a LOWEST AVERAGE CGPA by division (top = answer)", cgpa_mean.round(3))
show("Q3b LOWEST SINGLE CGPA by division (different reading of 'least CGPA')", cgpa_min)

print("\n=== 3. CANDIDATE EXTRA QUESTIONS ===")
show("Total number of students", len(df))
show("Mean age by gender", df.groupby("Gender")["Age"].mean().round(2))
show("Median CGPA overall", df["CGPA"].median())
show("Most common living style", df["Living_style"].value_counts().head(3))
show("Students per home division", df["Home_division"].value_counts())
show("Depression column distribution", df["Depression"].value_counts(dropna=False))
show("Depression by gender (row %)",
     pd.crosstab(df["Gender"], df["Depression"], normalize="index").round(3))
show("Mean CGPA by Living_style", df.groupby("Living_style")["CGPA"].mean().round(3))
