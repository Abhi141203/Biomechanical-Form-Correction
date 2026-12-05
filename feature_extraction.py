
import pandas as pd
import numpy as np
import math

# Input and output files
INPUT_FILE = "pose_landmarks.csv"
OUTPUT_FILE = "joint_angle_features.csv"

# Calculate angle between three points
def calculate_angle(a, b, c):

    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = (
        math.atan2(c[1] - b[1], c[0] - b[0])
        -
        math.atan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(radians * 180.0 / math.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


# Load extracted landmarks
print("Loading pose landmarks...")

df = pd.read_csv(INPUT_FILE)

print("Total frames:", len(df))


# Get landmark coordinates
def get_point(row, joint, side):

    x = row[f"{side}_{joint}_x"]
    y = row[f"{side}_{joint}_y"]

    visibility = row[f"{side}_{joint}_visibility"]

    if pd.isna(x) or pd.isna(y) or visibility < 0.5:
        return None

    return (x, y)


# Calculate angles for every frame
def extract_features(row):

    features = {}

    for side in ["left", "right"]:

        # Knee angle
        hip = get_point(row, "hip", side)
        knee = get_point(row, "knee", side)
        ankle = get_point(row, "ankle", side)

        if hip and knee and ankle:
            features[f"{side}_knee_angle"] = calculate_angle(
                hip, knee, ankle
            )
        else:
            features[f"{side}_knee_angle"] = np.nan

        # Elbow angle
        shoulder = get_point(row, "shoulder", side)
        elbow = get_point(row, "elbow", side)
        wrist = get_point(row, "wrist", side)

        if shoulder and elbow and wrist:
            features[f"{side}_elbow_angle"] = calculate_angle(
                shoulder, elbow, wrist
            )
        else:
            features[f"{side}_elbow_angle"] = np.nan

        # Hip angle
        if shoulder and hip and knee:
            features[f"{side}_hip_angle"] = calculate_angle(
                shoulder, hip, knee
            )
        else:
            features[f"{side}_hip_angle"] = np.nan

    return pd.Series(features)


print("Extracting joint angles...")

angle_features = df.apply(extract_features, axis=1)

# Combine original information and calculated angles
result = pd.concat([df, angle_features], axis=1)

# Save output
result.to_csv(OUTPUT_FILE, index=False)

print("\n========== FEATURE EXTRACTION SUMMARY ==========")

print("Total frames:", len(result))

print("Features generated:", len(angle_features.columns))

print("Output file:", OUTPUT_FILE)

print("\nJoint angle extraction completed successfully!")
