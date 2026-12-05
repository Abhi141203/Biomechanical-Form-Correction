
import pandas as pd
import numpy as np
from scipy import stats

# ==========================================================
# BIOMECHANICAL FORM EVALUATION
# ==========================================================

INPUT_FILE = "exercise_analysis_results.csv"

OUTPUT_FILE = "biomechanical_evaluation_results.csv"
SUMMARY_FILE = "biomechanical_group_comparison.csv"
STATISTICS_FILE = "biomechanical_statistical_results.csv"

ALPHA = 0.05

print("=" * 65)
print("BIOMECHANICAL FORM EVALUATION")
print("=" * 65)


# ==========================================================
# 1. LOAD AND VALIDATE DATASET
# ==========================================================

print("\nLoading dataset...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "video_path",
    "exercise",
    "subject_id",
    "quality",
    "joint_analyzed",
    "average_joint_angle",
    "minimum_joint_angle",
    "maximum_joint_angle"
]

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

# Clean categorical columns

for column in ["quality", "exercise", "joint_analyzed"]:
    df[column] = (
        df[column]
        .astype(str)
        .str.strip()
    )

df["quality"] = df["quality"].str.lower()
df["exercise"] = df["exercise"].str.lower()

df["subject_id"] = (
    df["subject_id"]
    .astype(str)
    .str.strip()
)

# Convert angle columns to numeric

angle_columns = [
    "average_joint_angle",
    "minimum_joint_angle",
    "maximum_joint_angle"
]

for column in angle_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove invalid records

df = df.dropna(
    subset=[
        "exercise",
        "quality",
        "subject_id",
        "joint_analyzed",
        "average_joint_angle"
    ]
)

df = df[
    df["quality"].isin(["good", "bad"])
].copy()

if df.empty:
    raise ValueError(
        "No valid good-quality or bad-quality records found."
    )

print("\nTotal valid records:", len(df))

print("\nQuality distribution:")
print(df["quality"].value_counts())

print("\nExercise distribution:")
print(df["exercise"].value_counts())


# ==========================================================
# 2. GENERATE GOOD-QUALITY REFERENCE VALUES
# ==========================================================

print("\nCalculating reference joint angles...")

reference = (
    df[df["quality"] == "good"]
    .groupby(
        ["exercise", "joint_analyzed"]
    )["average_joint_angle"]
    .agg(
        reference_mean="mean",
        reference_median="median",
        reference_std="std",
        reference_count="count"
    )
    .reset_index()
)

if reference.empty:
    raise ValueError(
        "No good-quality reference records found."
    )

print("\nREFERENCE ANGLES:")

print(
    reference.to_string(index=False)
)


# ==========================================================
# 3. COMPARE EACH VIDEO WITH REFERENCE
# ==========================================================

print("\nCalculating joint angle deviations...")

result = df.merge(
    reference,
    on=["exercise", "joint_analyzed"],
    how="left"
)

result["angle_deviation"] = (
    result["average_joint_angle"]
    - result["reference_median"]
)

result["absolute_deviation"] = (
    result["angle_deviation"].abs()
)

# Standardized deviation score

result["deviation_score"] = np.where(
    result["reference_std"].notna()
    & (result["reference_std"] > 0),

    result["angle_deviation"]
    / result["reference_std"],

    np.nan
)


# ==========================================================
# 4. GENERATE EXERCISE FEEDBACK
# ==========================================================

def generate_feedback(row):

    if pd.isna(row["deviation_score"]):
        return (
            "Insufficient reference variation "
            "for evaluation."
        )

    score = row["deviation_score"]

    if abs(score) <= 1:
        return (
            "Joint angle is within one reference "
            "standard deviation."
        )

    elif score > 1:
        return (
            "Joint angle is higher than the good-quality "
            "reference. Review exercise technique."
        )

    else:
        return (
            "Joint angle is lower than the good-quality "
            "reference. Review exercise technique."
        )


result["form_feedback"] = result.apply(
    generate_feedback,
    axis=1
)

# Descriptive flag, not a clinical diagnosis

result["deviation_flag"] = np.where(
    result["deviation_score"].abs() > 1,
    "Deviation detected",
    "Within reference range"
)

result.loc[
    result["deviation_score"].isna(),
    "deviation_flag"
] = "Insufficient reference data"


# ==========================================================
# 5. GOOD VS BAD QUALITY COMPARISON
# ==========================================================

print("\nComparing good and bad exercise quality...")

comparison = (
    df.groupby(
        ["exercise", "joint_analyzed", "quality"]
    )["average_joint_angle"]
    .agg(
        sample_count="count",
        mean_angle="mean",
        median_angle="median",
        std_angle="std",
        minimum_angle="min",
        maximum_angle="max"
    )
    .reset_index()
)


# ==========================================================
# 6. CALCULATE COHEN'S D EFFECT SIZE
# ==========================================================

print("\nCalculating Cohen's d...")

effect_sizes = []

for (exercise, joint), group in df.groupby(
    ["exercise", "joint_analyzed"]
):

    good = group.loc[
        group["quality"] == "good",
        "average_joint_angle"
    ].dropna()

    bad = group.loc[
        group["quality"] == "bad",
        "average_joint_angle"
    ].dropna()

    effect_size = np.nan

    if len(good) >= 2 and len(bad) >= 2:

        pooled_variance = (
            (len(good) - 1) * good.var(ddof=1)
            + (len(bad) - 1) * bad.var(ddof=1)
        ) / (
            len(good) + len(bad) - 2
        )

        if pooled_variance > 0:

            effect_size = (
                bad.mean() - good.mean()
            ) / np.sqrt(pooled_variance)

    effect_sizes.append({
        "exercise": exercise,
        "joint_analyzed": joint,
        "cohens_d": effect_size
    })

effect_df = pd.DataFrame(effect_sizes)

comparison = comparison.merge(
    effect_df,
    on=["exercise", "joint_analyzed"],
    how="left"
)


# ==========================================================
# 7. PARTICIPANT-LEVEL PAIRED STATISTICAL TEST
# ==========================================================

print("\nPerforming participant-level statistical tests...")

statistical_results = []

for (exercise, joint), group in df.groupby(
    ["exercise", "joint_analyzed"]
):

    # Average angle per participant and quality group

    participant_means = (
        group.groupby(
            ["subject_id", "quality"]
        )["average_joint_angle"]
        .mean()
        .unstack()
    )

    # Check whether both quality groups exist

    if not {"good", "bad"}.issubset(
        participant_means.columns
    ):

        print(
            f"Skipping {exercise} - {joint}: "
            "Both quality groups are not available."
        )

        continue

    # Retain participants with both conditions

    paired = participant_means[
        ["good", "bad"]
    ].dropna()

    good = paired["good"]
    bad = paired["bad"]

    n = len(paired)

    if n < 2:

        print(
            f"Skipping {exercise} - {joint}: "
            "Insufficient paired participants."
        )

        continue

    # Difference: bad minus good

    differences = bad - good

    mean_difference = differences.mean()

    std_difference = differences.std(ddof=1)

    # Paired t-test

    t_statistic, p_value = stats.ttest_rel(
        bad,
        good
    )

    # Confidence interval

    standard_error = (
        std_difference / np.sqrt(n)
    )

    critical_value = stats.t.ppf(
        1 - ALPHA / 2,
        df=n - 1
    )

    ci_lower = (
        mean_difference
        - critical_value * standard_error
    )

    ci_upper = (
        mean_difference
        + critical_value * standard_error
    )

    # Paired effect size: Cohen's dz

    if std_difference > 0:

        cohens_dz = (
            mean_difference / std_difference
        )

    else:
        cohens_dz = np.nan

    # Shapiro-Wilk normality test

    if 3 <= n <= 5000:

        shapiro_statistic, shapiro_p = (
            stats.shapiro(differences)
        )

    else:

        shapiro_statistic = np.nan
        shapiro_p = np.nan

    statistical_results.append({

        "exercise": exercise,

        "joint_analyzed": joint,

        "paired_participants": n,

        "good_mean_angle": good.mean(),

        "bad_mean_angle": bad.mean(),

        "mean_difference_bad_minus_good":
            mean_difference,

        "t_statistic": t_statistic,

        "p_value": p_value,

        "ci_95_lower": ci_lower,

        "ci_95_upper": ci_upper,

        "cohens_dz": cohens_dz,

        "shapiro_statistic": shapiro_statistic,

        "shapiro_p_value": shapiro_p,

        "normality_assumption": (
            "No evidence against normality"
            if pd.notna(shapiro_p)
            and shapiro_p >= ALPHA
            else (
                "Normality assumption may be violated"
                if pd.notna(shapiro_p)
                else "Not assessed"
            )
        )
    })


# ==========================================================
# 8. MULTIPLE COMPARISON CORRECTION (HOLM)
# ==========================================================

print("\nApplying Holm multiple-testing correction...")

statistics_df = pd.DataFrame(
    statistical_results
)

if not statistics_df.empty:

    p_values = pd.to_numeric(
        statistics_df["p_value"],
        errors="coerce"
    ).to_numpy(dtype=float)

    adjusted_p_values = np.full(
        len(p_values),
        np.nan
    )

    valid_indices = np.where(
        np.isfinite(p_values)
    )[0]

    if len(valid_indices) > 0:

        valid_p_values = p_values[valid_indices]

        # Holm step-down correction

        sorted_order = np.argsort(valid_p_values)

        sorted_p_values = valid_p_values[
            sorted_order
        ]

        number_of_tests = len(sorted_p_values)

        adjusted_sorted = np.maximum.accumulate(
            [
                min(
                    (number_of_tests - i) * p,
                    1.0
                )
                for i, p in enumerate(sorted_p_values)
            ]
        )

        adjusted_valid = np.empty_like(
            adjusted_sorted
        )

        adjusted_valid[sorted_order] = (
            adjusted_sorted
        )

        adjusted_p_values[valid_indices] = (
            adjusted_valid
        )

    statistics_df["holm_adjusted_p_value"] = (
        adjusted_p_values
    )

    statistics_df["significant"] = (
        statistics_df["holm_adjusted_p_value"]
        < ALPHA
    )

    statistics_df["significance"] = np.where(
        statistics_df["significant"],
        "Statistically significant",
        "Not statistically significant"
    )

else:

    statistics_df = pd.DataFrame(
        columns=[
            "exercise",
            "joint_analyzed",
            "paired_participants",
            "good_mean_angle",
            "bad_mean_angle",
            "mean_difference_bad_minus_good",
            "t_statistic",
            "p_value",
            "ci_95_lower",
            "ci_95_upper",
            "cohens_dz",
            "shapiro_statistic",
            "shapiro_p_value",
            "normality_assumption",
            "holm_adjusted_p_value",
            "significant",
            "significance"
        ]
    )

print("\nStatistical testing results:")

if not statistics_df.empty:

    print(
        statistics_df[
            [
                "exercise",
                "joint_analyzed",
                "paired_participants",
                "p_value",
                "holm_adjusted_p_value",
                "significance"
            ]
        ].to_string(index=False)
    )

else:

    print(
        "No sufficient matched participant data "
        "for statistical testing."
    )


# ==========================================================
# 9. SAVE OUTPUT FILES
# ==========================================================

print("\nSaving evaluation results...")

result.to_csv(
    OUTPUT_FILE,
    index=False
)

comparison.to_csv(
    SUMMARY_FILE,
    index=False
)

statistics_df.to_csv(
    STATISTICS_FILE,
    index=False
)


# ==========================================================
# 10. DISPLAY FINAL RESULTS
# ==========================================================

print("\n" + "=" * 65)
print("BIOMECHANICAL EVALUATION SUMMARY")
print("=" * 65)

print("\nTotal videos evaluated:", len(result))

print("\nExercise distribution:")
print(result["exercise"].value_counts())

print("\nQuality distribution:")
print(result["quality"].value_counts())

print("\nJoint deviation distribution:")
print(result["deviation_flag"].value_counts())


# ==========================================================
# 11. DISPLAY GROUP COMPARISON
# ==========================================================

print("\n" + "=" * 65)
print("GOOD VS BAD QUALITY COMPARISON")
print("=" * 65)

print(
    comparison.to_string(index=False)
)


# ==========================================================
# 12. DISPLAY PARTICIPANT-LEVEL STATISTICS
# ==========================================================

print("\n" + "=" * 65)
print("PARTICIPANT-LEVEL STATISTICAL RESULTS")
print("=" * 65)

if not statistics_df.empty:

    print(
        statistics_df.to_string(index=False)
    )

else:

    print(
        "No sufficient matched participant data "
        "for statistical testing."
    )


# ==========================================================
# 13. DISPLAY EVALUATION PREVIEW
# ==========================================================

print("\n" + "=" * 65)
print("EVALUATION PREVIEW")
print("=" * 65)

print(
    result[
        [
            "exercise",
            "quality",
            "average_joint_angle",
            "reference_median",
            "angle_deviation",
            "deviation_flag",
            "form_feedback"
        ]
    ].head(10).to_string(index=False)
)


# ==========================================================
# 14. DISPLAY SAVED FILES
# ==========================================================

print("\n" + "=" * 65)
print("SAVED FILES")
print("=" * 65)

print(OUTPUT_FILE)
print(SUMMARY_FILE)
print(STATISTICS_FILE)

print("\nBiomechanical evaluation completed successfully!")
