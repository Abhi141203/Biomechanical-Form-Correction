
import pandas as pd

df = pd.read_csv("exercise_analysis_results.csv")

print("\nTOTAL RECORDS:", len(df))

print("\nPARTICIPANT COLUMN:")
print(df["subject_id"].head(10))

print("\nUNIQUE PARTICIPANTS:")
print(df["subject_id"].nunique())

print("\nPARTICIPANT DISTRIBUTION:")
print(df["subject_id"].value_counts())

print("\nUNKNOWN PARTICIPANTS:")
print((df["subject_id"].astype(str).str.lower()
       == "unknown").sum())

print("\nPARTICIPANT VS EXERCISE:")
print(pd.crosstab(df["subject_id"], df["exercise"]))

print("\nPARTICIPANT VS QUALITY:")
print(pd.crosstab(df["subject_id"], df["quality"]))

print("\nPARTICIPANT ANALYSIS COMPLETED")
