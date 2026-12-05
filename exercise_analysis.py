
import pandas as pd
import numpy as np

# =====================================
# FILE CONFIGURATION
# =====================================

INPUT_FILE = "joint_angle_features.csv"
OUTPUT_FILE = "exercise_analysis_results.csv"

print("Loading dataset...")

try:
    df = pd.read_csv(INPUT_FILE)
except FileNotFoundError:
    print("ERROR: Input file not found!")
    exit()

# =====================================
# DATASET INFORMATION
# =====================================

print("\n========== DATASET INFORMATION ==========")

print("Total frames:", len(df))

# Remove accidental spaces from column names
df.columns = df.columns.str.strip()

print("\nExercise column exists:", "exercise" in df.columns)

# =====================================
# REQUIRED COLUMN VALIDATION
# =====================================

required_columns = [
    "video_path",
    "exercise",
    "subject_id",
    "quality",
    "view",
    "left_knee_angle",
    "right_knee_angle",
    "left_elbow_angle",
    "right_elbow_angle"
]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    print("ERROR: Missing columns:", missing)
    exit()

print("\nAll required columns found!")

# Convert joint angles to numeric values
angle_columns = [
    "left_knee_angle",
    "right_knee_angle",
    "left_elbow_angle",
    "right_elbow_angle"
]

for col in angle_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# =====================================
# EXERCISE ANALYSIS
# =====================================

print("\nAnalyzing exercises...")

group_columns = [
    "video_path",
    "exercise",
    "subject_id",
    "quality",
    "view"
]

analysis_rows = []

# Use groupby iteration instead of groupby.apply
for keys, group in df.groupby(
    group_columns,
    dropna=False,
    sort=False
):

    video_path, exercise, subject_id, quality, view = keys

    exercise_name = str(exercise).lower()

    # Select relevant joint angles
    if "squat" in exercise_name:

        angles = pd.concat([
            group["left_knee_angle"],
            group["right_knee_angle"]
        ]).dropna()

        joint = "Knee"

    elif "bicep" in exercise_name:

        angles = pd.concat([
            group["left_elbow_angle"],
            group["right_elbow_angle"]
        ]).dropna()

        joint = "Elbow"

    else:

        angles = pd.Series(dtype=float)
        joint = "Other"

    # Calculate statistics
    if len(angles) > 0:
        average_angle = angles.mean()
        minimum_angle = angles.min()
        maximum_angle = angles.max()
    else:
        average_angle = np.nan
        minimum_angle = np.nan
        maximum_angle = np.nan

    # Store results
    analysis_rows.append({
        "video_path": video_path,
        "exercise": exercise,
        "subject_id": subject_id,
        "quality": quality,
        "view": view,
        "total_frames": len(group),
        "joint_analyzed": joint,
        "average_joint_angle": average_angle,
        "minimum_joint_angle": minimum_angle,
        "maximum_joint_angle": maximum_angle
    })


# =====================================
# CREATE RESULTS DATAFRAME
# =====================================

analysis = pd.DataFrame(analysis_rows)

# =====================================
# SAVE RESULTS
# =====================================

analysis.to_csv(OUTPUT_FILE, index=False)

# =====================================
# DISPLAY SUMMARY
# =====================================

print("\n========== EXERCISE ANALYSIS SUMMARY ==========")

print("Total videos analyzed:", len(analysis))

print("\nExercise counts:")
print(analysis["exercise"].value_counts())

print("\nJoint analysis counts:")
print(analysis["joint_analyzed"].value_counts())

print("\nAnalysis preview:")
print(analysis.head(10).to_string(index=False))

print("\nOutput file:", OUTPUT_FILE)

print("\nExercise analysis completed successfully!")

print("==============================================")
