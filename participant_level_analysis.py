
import pandas as pd

df = pd.read_csv("exercise_analysis_results.csv")

# Participant, exercise and quality distribution
print("\nPARTICIPANT-EXERCISE-QUALITY DISTRIBUTION")

table = pd.crosstab(
    [df["subject_id"], df["exercise"]],
    df["quality"]
)

print(table.to_string())

# Calculate participant-level mean joint angles
summary = (
    df.groupby(
        ["subject_id", "exercise", "quality"]
    )["average_joint_angle"]
    .agg(
        sample_count="count",
        mean_angle="mean",
        std_angle="std"
    )
    .reset_index()
)

summary.to_csv(
    "participant_level_summary.csv",
    index=False
)

print("\nPARTICIPANT LEVEL SUMMARY")
print(summary.head(20).to_string(index=False))

print("\nSaved: participant_level_summary.csv")
print("\nPARTICIPANT ANALYSIS COMPLETED")
