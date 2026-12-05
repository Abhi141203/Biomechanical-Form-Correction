
from pathlib import Path
import pandas as pd
import cv2

# Load filtered dataset
df = pd.read_csv("filtered_dataset.csv")

print("\n========== DATASET VALIDATION ==========")
print("Total selected videos:", len(df))

valid_records = []
invalid_records = []

for index, row in df.iterrows():

    video_path = Path(row["video_path"])

    if not video_path.exists():
        invalid_records.append({
            "video": str(video_path),
            "reason": "File not found"
        })
        continue

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        invalid_records.append({
            "video": str(video_path),
            "reason": "Cannot open video"
        })
        continue

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Try reading an actual frame
    success, frame = cap.read()
    cap.release()

    if not success or frame is None or frame_count <= 0:
        invalid_records.append({
            "video": str(video_path),
            "reason": "No readable frames"
        })
        continue

    duration = frame_count / fps if fps > 0 else 0

    record = row.to_dict()
    record.update({
        "frame_count": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
        "duration_seconds": round(duration, 2)
    })

    valid_records.append(record)

# Save results
valid_df = pd.DataFrame(valid_records)
invalid_df = pd.DataFrame(invalid_records)

valid_df.to_csv("validated_dataset.csv", index=False)
invalid_df.to_csv("invalid_videos.csv", index=False)

print("\n========== VALIDATION RESULTS ==========")
print("Valid videos:", len(valid_df))
print("Invalid videos:", len(invalid_df))

if not valid_df.empty:

    print("\nEXERCISE COUNTS:")
    print(valid_df["exercise"].value_counts())

    print("\nQUALITY COUNTS:")
    print(valid_df["quality"].value_counts())

    print("\nEXERCISE / QUALITY / VIEW:")
    print(
        valid_df.groupby(
            ["exercise", "quality", "view"]
        ).size().to_string()
    )

    print("\nVIDEO RESOLUTION:")
    print(
        valid_df.groupby(
            ["width", "height"]
        ).size().to_string()
    )

    print("\nUNIQUE PARTICIPANTS:",
          valid_df["subject_id"].nunique())

    print("\nUNKNOWN PARTICIPANT IDs:",
          (valid_df["subject_id"] == "unknown").sum())

print("\nSaved: validated_dataset.csv")
print("Saved: invalid_videos.csv")
print("\nValidation completed.")
